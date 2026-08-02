"""Tool layer exposed to the LLM.

Tools are built per-run by :func:`build_tools`, closing over a :class:`Sandbox`
instance. Two sets are exported:

  * ``read_tools``  - safe, used by the explore node
  * ``write_tools`` - mutating, used only by the edit node

Restricting the explore node to read-only tools is a deliberate design choice:
the agent physically cannot modify the repo before a plan exists.

Every tool returns a plain string. Errors are returned as text rather than
raised, so the model can read the failure and correct itself instead of
crashing the graph.
"""

from __future__ import annotations

import functools
from typing import Callable

from langchain_core.tools import StructuredTool

from .console import log_tool
from .sandbox import Sandbox, SandboxError


def _safe(fn: Callable[..., str]) -> Callable[..., str]:
    """Turn sandbox violations into model-readable error text."""

    @functools.wraps(fn)
    def wrapper(**kwargs: object) -> str:
        try:
            return fn(**kwargs)
        except SandboxError as exc:
            return f"ERROR: {exc}"
        except Exception as exc:  # pragma: no cover - defensive
            return f"ERROR: {type(exc).__name__}: {exc}"

    return wrapper


def build_tools(sandbox: Sandbox) -> tuple[list[StructuredTool], list[StructuredTool]]:
    """Return ``(read_tools, write_tools)`` bound to this sandbox."""

    # ------------------------------------------------------------- read-only --

    def list_tree(subdir: str = ".", max_depth: int = 3) -> str:
        """List the repository file tree, excluding node_modules and build output.

        Start here. Use a small max_depth first, then drill into subdirectories.
        """
        log_tool("list_tree", subdir=subdir, max_depth=max_depth)
        lines = sandbox.tree(subdir, max_depth)
        if not lines:
            return f"(empty or excluded: {subdir})"
        return "\n".join(lines[:400])

    def read_file(path: str, start: int = 1, end: int | None = None) -> str:
        """Read a text file with line numbers. Prefer a line range for large files."""
        log_tool("read_file", path=path, start=start, end=end)
        return sandbox.read(path, start, end)

    def search_code(pattern: str, glob: str | None = None) -> str:
        """Case-insensitive substring search across the repo.

        Returns ``path:line: text`` hits. Use this to locate routes, schema
        definitions, handlers, or any symbol before reading whole files.
        """
        log_tool("search_code", pattern=pattern, glob=glob)
        hits = sandbox.search(pattern, glob)
        if not hits:
            return f"No matches for {pattern!r}."
        return "\n".join(hits)

    # ---------------------------------------------------------------- write --

    def write_file(path: str, content: str) -> str:
        """Create a new file, or fully overwrite an existing one.

        Prefer ``apply_patch`` for files that already exist; full overwrites
        produce noisy diffs and risk dropping code you did not read.
        """
        log_tool("write_file", path=path)
        return sandbox.write(path, content)

    def apply_patch(
        path: str, old_str: str, new_str: str, replace_all: bool = False
    ) -> str:
        """Replace an exact string in a file. The preferred way to edit code.

        ``old_str`` must be copied verbatim from a previous ``read_file`` call,
        including indentation, and must be unique unless ``replace_all`` is set.
        """
        log_tool("apply_patch", path=path)
        return sandbox.patch(path, old_str, new_str, replace_all)

    def run_command(command: str, timeout: int = 120) -> str:
        """Run an allowlisted command (node, npm, npx, git) inside the repo.

        Use ``node --check <file>`` to validate syntax after editing.
        """
        log_tool("run_command", command=command)
        code, out = sandbox.run(command, timeout)
        return f"exit={code}\n{out or '(no output)'}"

    read_tools = [
        StructuredTool.from_function(func=_safe(list_tree), name="list_tree",
                                     description=list_tree.__doc__),
        StructuredTool.from_function(func=_safe(read_file), name="read_file",
                                     description=read_file.__doc__),
        StructuredTool.from_function(func=_safe(search_code), name="search_code",
                                     description=search_code.__doc__),
    ]

    write_tools = read_tools + [
        StructuredTool.from_function(func=_safe(write_file), name="write_file",
                                     description=write_file.__doc__),
        StructuredTool.from_function(func=_safe(apply_patch), name="apply_patch",
                                     description=apply_patch.__doc__),
        StructuredTool.from_function(func=_safe(run_command), name="run_command",
                                     description=run_command.__doc__),
    ]

    return read_tools, write_tools
