"""Filesystem + process sandbox.

Every tool call funnels through this class. It is the single place that decides
whether the agent is allowed to touch a path or run a command, which keeps the
security story auditable rather than scattered across six tool functions.

Guarantees:
  * No read or write can escape ``repo_path`` (``..`` and absolute paths are
    rejected after full symlink resolution).
  * Only allowlisted executables can be run, and never through a shell.
  * Noise directories (``node_modules``, ``.git``) are excluded from listings
    so exploration stays cheap in tokens.
"""

from __future__ import annotations

import fnmatch
import os
import shlex
import subprocess
from pathlib import Path

EXCLUDED_DIRS = {
    "node_modules",
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    "coverage",
    ".pytest_cache",
}

# Binary / bulky extensions the agent should never pull into context.
EXCLUDED_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".pdf", ".zip",
    ".woff", ".woff2", ".ttf", ".eot", ".mp4", ".mp3", ".lock",
}

# Executables the agent may invoke. Anything else is refused.
ALLOWED_COMMANDS = {"node", "npm", "npx", "git", "ls", "cat"}

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 400_000


class SandboxError(Exception):
    """Raised when a tool call violates a sandbox rule."""


class Sandbox:
    def __init__(self, repo_path: str | Path) -> None:
        root = Path(repo_path).expanduser().resolve()
        if not root.is_dir():
            raise SandboxError(f"Repository path is not a directory: {root}")
        self.root = root

    # ---------------------------------------------------------------- paths --

    def resolve(self, rel_path: str) -> Path:
        """Resolve a repo-relative path, refusing anything outside the root."""
        if not rel_path or rel_path.strip() in {"", "."}:
            return self.root

        candidate = Path(rel_path.strip())
        if candidate.is_absolute():
            # Tolerate an absolute path that already points inside the repo;
            # reject everything else.
            resolved = candidate.resolve()
            if not self._contains(resolved):
                raise SandboxError(
                    f"Absolute paths outside the repository are not allowed: {rel_path}"
                )
            return resolved

        resolved = (self.root / candidate).resolve()
        if not self._contains(resolved):
            raise SandboxError(f"Path escapes the repository sandbox: {rel_path}")
        return resolved

    def _contains(self, path: Path) -> bool:
        return path == self.root or self.root in path.parents

    def relative(self, path: Path) -> str:
        return str(path.relative_to(self.root))

    @staticmethod
    def _is_excluded(path: Path) -> bool:
        if any(part in EXCLUDED_DIRS for part in path.parts):
            return True
        return path.suffix.lower() in EXCLUDED_SUFFIXES

    # ----------------------------------------------------------------- tree --

    def tree(self, subdir: str = ".", max_depth: int = 3) -> list[str]:
        """Return an indented listing of the repo, excluding noise directories."""
        base = self.resolve(subdir)
        lines: list[str] = []

        def walk(directory: Path, depth: int) -> None:
            if depth > max_depth:
                return
            try:
                entries = sorted(
                    directory.iterdir(), key=lambda p: (p.is_file(), p.name.lower())
                )
            except PermissionError:
                return
            for entry in entries:
                if entry.name in EXCLUDED_DIRS or entry.name.startswith("."):
                    continue
                indent = "  " * depth
                if entry.is_dir():
                    lines.append(f"{indent}{entry.name}/")
                    walk(entry, depth + 1)
                elif entry.suffix.lower() not in EXCLUDED_SUFFIXES:
                    size = entry.stat().st_size
                    lines.append(f"{indent}{entry.name} ({size}b)")

        walk(base, 0)
        return lines

    # ----------------------------------------------------------------- read --

    def read(self, rel_path: str, start: int = 1, end: int | None = None) -> str:
        path = self.resolve(rel_path)
        if not path.is_file():
            raise SandboxError(f"Not a file: {rel_path}")
        if path.stat().st_size > MAX_READ_BYTES:
            raise SandboxError(f"File too large to read in full: {rel_path}")

        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start)
        end = len(lines) if end is None else min(end, len(lines))
        window = lines[start - 1 : end]
        width = len(str(end))
        body = "\n".join(
            f"{str(start + i).rjust(width)}| {line}" for i, line in enumerate(window)
        )
        header = f"# {rel_path} (lines {start}-{end} of {len(lines)})"
        return f"{header}\n{body}"

    def read_raw(self, rel_path: str) -> str:
        return self.resolve(rel_path).read_text(encoding="utf-8", errors="replace")

    # ---------------------------------------------------------------- write --

    def write(self, rel_path: str, content: str) -> str:
        if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            raise SandboxError("Refusing to write an implausibly large file.")
        path = self.resolve(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.exists()
        path.write_text(content, encoding="utf-8")
        return f"{'Updated' if existed else 'Created'} {rel_path} "\
               f"({len(content.splitlines())} lines)."

    def patch(self, rel_path: str, old: str, new: str, replace_all: bool = False) -> str:
        """Exact-match string replacement. Refuses ambiguous matches."""
        path = self.resolve(rel_path)
        if not path.is_file():
            raise SandboxError(f"Cannot patch a file that does not exist: {rel_path}")

        original = path.read_text(encoding="utf-8")
        count = original.count(old)
        if count == 0:
            raise SandboxError(
                f"old_str not found in {rel_path}. Re-read the file and copy the "
                "exact text, including indentation."
            )
        if count > 1 and not replace_all:
            raise SandboxError(
                f"old_str appears {count} times in {rel_path}. Include more "
                "surrounding context to make it unique, or set replace_all=true."
            )

        updated = original.replace(old, new) if replace_all else original.replace(old, new, 1)
        path.write_text(updated, encoding="utf-8")
        return f"Patched {rel_path} ({count if replace_all else 1} replacement(s))."

    # --------------------------------------------------------------- search --

    def search(self, pattern: str, glob: str | None = None, max_results: int = 60) -> list[str]:
        """Literal, case-insensitive substring search across text files."""
        needle = pattern.lower()
        hits: list[str] = []

        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [
                d for d in dirnames if d not in EXCLUDED_DIRS and not d.startswith(".")
            ]
            for filename in filenames:
                full = Path(dirpath) / filename
                if self._is_excluded(full.relative_to(self.root)):
                    continue
                rel = str(full.relative_to(self.root))
                if glob and not fnmatch.fnmatch(rel, glob):
                    continue
                try:
                    if full.stat().st_size > MAX_READ_BYTES:
                        continue
                    text = full.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if needle in line.lower():
                        hits.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                        if len(hits) >= max_results:
                            return hits
        return hits

    # ------------------------------------------------------------- commands --

    def run(self, command: str, timeout: int = 120) -> tuple[int, str]:
        """Run an allowlisted command inside the repo, without a shell."""
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            raise SandboxError(f"Could not parse command: {exc}") from exc
        if not argv:
            raise SandboxError("Empty command.")
        if argv[0] not in ALLOWED_COMMANDS:
            raise SandboxError(
                f"Command '{argv[0]}' is not allowed. "
                f"Allowed: {', '.join(sorted(ALLOWED_COMMANDS))}."
            )

        try:
            proc = subprocess.run(  # noqa: S603 - argv form, no shell
                argv,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return 124, f"Command timed out after {timeout}s."
        except FileNotFoundError:
            return 127, f"Executable not found: {argv[0]}"

        output = (proc.stdout + proc.stderr).strip()
        return proc.returncode, output[-6000:]

    # ------------------------------------------------------------------ git --

    def diff_stat(self) -> str:
        code, out = self.run("git diff --stat")
        return out if code == 0 and out else "(no tracked changes detected)"

    def diff(self) -> str:
        code, out = self.run("git diff")
        return out if code == 0 else ""
