"""Typed state and structured-output schemas for the coding agent.

Everything the LLM produces at a node boundary is validated into one of these
Pydantic models, so downstream nodes consume data instead of re-parsing prose.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Structured LLM outputs
# --------------------------------------------------------------------------- #


class KeyFile(BaseModel):
    """A file the agent judged relevant to the request during exploration."""

    path: str = Field(description="Repo-relative path.")
    role: str = Field(description="What this file does in the project, one line.")
    relevance: str = Field(description="Why it matters for the current request.")


class RepoMap(BaseModel):
    """The agent's understanding of the target repository.

    Produced by the explore node. Nothing here is hardcoded: every field is
    discovered at runtime, which is what lets the agent handle repositories and
    requests it has never seen.
    """

    language: str = Field(description="Primary language.")
    framework: str = Field(description="Framework or stack.")
    entrypoint: str = Field(description="How the app starts.")
    architecture: str = Field(description="How the code is organised, 2-4 sentences.")
    key_files: list[KeyFile] = Field(default_factory=list)
    conventions: list[str] = Field(
        default_factory=list,
        description="Observed style conventions to imitate (module system, "
        "quoting, error handling, naming).",
    )
    has_tests: bool = Field(
        default=False, description="Whether a runnable test suite exists."
    )


class PlanStep(BaseModel):
    """One intended file change. Written before any bytes are touched."""

    path: str = Field(description="Repo-relative file to create or modify.")
    action: Literal["create", "modify"] = "modify"
    intent: str = Field(description="Concretely what to change in this file.")
    reason: str = Field(description="Why this change serves the user's request.")


class Plan(BaseModel):
    """The execution plan surfaced to the user before the edit phase runs."""

    interpretation: str = Field(
        description="How the agent understands the request in this codebase's terms."
    )
    approach: str = Field(description="The chosen approach and why, 2-4 sentences.")
    steps: list[PlanStep] = Field(min_length=1)
    verification: list[str] = Field(
        default_factory=list,
        description="Shell commands that would prove the change works.",
    )
    risks: list[str] = Field(
        default_factory=list,
        description="Ways this change could break existing behaviour.",
    )


class AppliedChange(BaseModel):
    """A change the edit node actually committed to disk."""

    path: str
    action: Literal["create", "modify"]
    summary: str


class CommandResult(BaseModel):
    command: str
    exit_code: int
    output: str
    ok: bool


class VerifyReport(BaseModel):
    passed: bool
    results: list[CommandResult] = Field(default_factory=list)
    nothing_verified: bool = False

    def failures(self) -> list[CommandResult]:
        return [r for r in self.results if not r.ok]

    def failure_text(self) -> str:
        return "\n\n".join(
            f"$ {r.command}\n(exit {r.exit_code})\n{r.output[-2000:]}"
            for r in self.failures()
        )


# --------------------------------------------------------------------------- #
# Graph state
# --------------------------------------------------------------------------- #


def _extend(left: list, right: list) -> list:
    """Reducer so nodes can append to lists without clobbering prior entries."""
    return (left or []) + (right or [])


class AgentState(TypedDict, total=False):
    """State threaded through the LangGraph state machine."""

    request: str
    repo_path: str
    repo_map: RepoMap | None
    plan: Plan | None
    changes: Annotated[list[AppliedChange], _extend]
    verification: VerifyReport | None
    repair_attempts: int
    summary: str | None
