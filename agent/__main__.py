"""CLI entrypoint.

The request is an arbitrary free-text string. Nothing about the assignment's
specific task is baked in, which is what lets the same command handle a brand
new product request during the follow-up interview.

    python -m agent "<any request>" --repo ../node-easy-notes-app
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import console
from .config import load_settings
from .graph import run_agent
from .sandbox import SandboxError


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="agent",
        description="An AI coding agent that explores a repository, plans a "
                    "change, implements it, verifies it, and reports back.",
    )
    parser.add_argument("request", help="The product request, in plain English.")
    parser.add_argument(
        "--repo", required=True, help="Path to the target repository checkout."
    )
    parser.add_argument(
        "--model", default=None, help="Override the OpenRouter model slug."
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.model)
    except SystemExit as exc:
        print(console.red(str(exc)))
        return 2

    repo = Path(args.repo).expanduser().resolve()

    print(console.bold("\nAI Coding Agent"))
    print(console.dim(f"  repo    {repo}"))
    print(console.dim(f"  model   {settings.model}"))
    print(console.dim(f"  request {args.request}"))

    if not (repo / ".git").exists():
        console.warn(
            "Target is not a git checkout — diffs and rollback will be limited."
        )

    try:
        state = run_agent(args.request, str(repo), settings)
    except SandboxError as exc:
        print(console.red(f"\nSandbox error: {exc}"))
        return 1
    except KeyboardInterrupt:
        print(console.yellow("\nInterrupted. Run `git diff` to inspect partial work."))
        return 130

    report = state.get("verification")
    if report:
        if not report.passed:
            print(console.yellow("\nFinished with failing verification steps — see above."))
            return 1
        if getattr(report, "nothing_verified", False):
            print(
                console.yellow(
                    "\nFinished but nothing was verified (no syntax checks or tests were executed)."
                )
            )
            return 1

    print(console.green("\nDone. Review the changes with `git diff`."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
