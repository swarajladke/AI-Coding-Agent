"""Minimal console output.

The agent's reasoning is meant to be watchable in real time (this is what the
screen recording shows), so tool calls and node transitions are streamed to
stdout as they happen. No third-party TUI dependency.
"""

from __future__ import annotations

import os
import sys

_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


def dim(text: str) -> str:
    return _c("2", text)


def bold(text: str) -> str:
    return _c("1", text)


def cyan(text: str) -> str:
    return _c("36", text)


def green(text: str) -> str:
    return _c("32", text)


def red(text: str) -> str:
    return _c("31", text)


def yellow(text: str) -> str:
    return _c("33", text)


def node(name: str) -> None:
    """Announce entry into a graph node."""
    bar = "─" * (66 - len(name))
    print(f"\n{cyan('┌─ ' + bold(name.upper()) + ' ')}{cyan(bar)}")


def log_tool(name: str, **kwargs: object) -> None:
    args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items() if v is not None)
    print(dim(f"│  → {name}({args})"))


def info(text: str) -> None:
    for line in str(text).splitlines():
        print(f"│  {line}")


def ok(text: str) -> None:
    print(f"│  {green('✓')} {text}")


def warn(text: str) -> None:
    print(f"│  {yellow('!')} {text}")


def fail(text: str) -> None:
    print(f"│  {red('✗')} {text}")


def rule() -> None:
    print(cyan("└" + "─" * 70))
