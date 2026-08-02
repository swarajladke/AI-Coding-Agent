"""The five graph nodes.

Each node has one job, reads a narrow slice of state, and returns only the keys
it owns. That separation is the whole reason for using a state machine instead
of one long ReAct loop: the plan becomes an inspectable artifact, and repair is
a bounded cycle rather than an agent flailing until the tokens run out.
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from . import console
from .config import Settings
from .llm import last_text, run_tool_loop, structured
from .models import (
    AgentState,
    AppliedChange,
    CommandResult,
    Plan,
    RepoMap,
    VerifyReport,
)
from .prompts import (
    EDIT_SYSTEM,
    EXPLORE_SYSTEM,
    PLAN_SYSTEM,
    REPAIR_SYSTEM,
    SUMMARY_SYSTEM,
)
from .sandbox import Sandbox


class Nodes:
    """Node implementations bound to one run's llm, sandbox and tools."""

    def __init__(self, llm, sandbox: Sandbox, read_tools, write_tools, settings: Settings):
        self.llm = llm
        self.sandbox = sandbox
        self.read_tools = read_tools
        self.write_tools = write_tools
        self.settings = settings

    def _read_package_json(self) -> dict | None:
        try:
            raw = self.sandbox.read_raw("package.json")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _is_allowed_verify_cmd(self, cmd: str, repo_map: RepoMap | None) -> bool:
        c = cmd.strip()
        if c.startswith("node --check "):
            return True
        if c == "git status" or c.startswith("git status "):
            return True
        if c == "git diff" or c.startswith("git diff "):
            return True

        if c == "npm test" or c == "npm run lint":
            pkg = self._read_package_json()
            if not pkg:
                return False
            scripts = pkg.get("scripts", {})
            if not isinstance(scripts, dict):
                return False
            if c == "npm test":
                if not (repo_map and repo_map.has_tests):
                    return False
                test_script = str(scripts.get("test", ""))
                if not test_script or "no test specified" in test_script.lower():
                    return False
                return True
            if c == "npm run lint":
                return "lint" in scripts

        return False

    # ------------------------------------------------------------- explore --

    def explore(self, state: AgentState) -> AgentState:
        """Build a RepoMap from scratch using read-only tools."""
        console.node("explore")

        messages = [
            SystemMessage(content=EXPLORE_SYSTEM),
            HumanMessage(
                content=(
                    f"Repository root: {self.sandbox.root}\n"
                    f"Request to be implemented later:\n{state['request']}\n\n"
                    "Explore the repository now."
                )
            ),
        ]
        messages = run_tool_loop(
            self.llm, self.read_tools, messages, self.settings.max_explore_steps
        )

        messages.append(
            HumanMessage(
                content="Now express your findings as a structured repository map."
            )
        )
        repo_map = structured(self.llm, RepoMap, messages)

        console.info(f"Stack:      {repo_map.language} / {repo_map.framework}")
        console.info(f"Entrypoint: {repo_map.entrypoint}")
        console.info(f"Tests:      {'yes' if repo_map.has_tests else 'none found'}")
        console.info("Key files identified:")
        for kf in repo_map.key_files:
            console.info(f"  - {kf.path} — {kf.role}")
        console.rule()
        return {"repo_map": repo_map}

    # ---------------------------------------------------------------- plan --

    def plan(self, state: AgentState) -> AgentState:
        """Turn the RepoMap plus the request into an ordered, inspectable plan."""
        console.node("plan")
        repo_map: RepoMap = state["repo_map"]

        messages = [
            SystemMessage(content=PLAN_SYSTEM),
            HumanMessage(
                content=(
                    f"USER REQUEST:\n{state['request']}\n\n"
                    f"REPOSITORY MAP:\n{repo_map.model_dump_json(indent=2)}\n\n"
                    "Produce the execution plan."
                )
            ),
        ]
        plan = structured(self.llm, Plan, messages)

        console.info(console.bold("Interpretation"))
        console.info(f"  {plan.interpretation}")
        console.info(console.bold("Approach"))
        console.info(f"  {plan.approach}")
        console.info(console.bold(f"Steps ({len(plan.steps)})"))
        for i, step in enumerate(plan.steps, 1):
            console.info(f"  {i}. [{step.action}] {step.path}")
            console.info(f"     {step.intent}")
        if plan.risks:
            console.info(console.bold("Risks"))
            for risk in plan.risks:
                console.info(f"  - {risk}")
        console.rule()
        return {"plan": plan, "repair_attempts": 0}

    # ---------------------------------------------------------------- edit --

    def edit(self, state: AgentState) -> AgentState:
        """Execute plan steps, or repair a failed verification."""
        plan: Plan = state["plan"]
        report: VerifyReport | None = state.get("verification")
        repairing = report is not None and not report.passed

        console.node("repair" if repairing else "edit")

        if repairing:
            attempt = state.get("repair_attempts", 0) + 1
            console.warn(f"Repair attempt {attempt}/{self.settings.max_repair_attempts}")
            messages = [
                SystemMessage(content=REPAIR_SYSTEM),
                HumanMessage(
                    content=(
                        f"ORIGINAL REQUEST:\n{state['request']}\n\n"
                        f"CHANGES ALREADY APPLIED:\n"
                        + "\n".join(f"- {c.path}: {c.summary}" for c in state.get("changes", []))
                        + f"\n\nFAILED VERIFICATION:\n{report.failure_text()}"
                    )
                ),
            ]
            messages = run_tool_loop(
                self.llm, self.write_tools, messages, self.settings.max_edit_steps
            )
            console.ok("Repair pass complete.")
            console.rule()
            return {
                "repair_attempts": attempt,
                "verification": None,
                "changes": [
                    AppliedChange(
                        path="(repair)",
                        action="modify",
                        summary=last_text(messages)[:300] or "Applied repair edits.",
                    )
                ],
            }

        applied: list[AppliedChange] = []
        repo_map: RepoMap = state["repo_map"]

        for i, step in enumerate(plan.steps, 1):
            console.info(console.bold(f"Step {i}/{len(plan.steps)}: {step.path}"))
            messages = [
                SystemMessage(content=EDIT_SYSTEM),
                HumanMessage(
                    content=(
                        f"USER REQUEST:\n{state['request']}\n\n"
                        f"CODEBASE CONVENTIONS TO MATCH:\n"
                        + "\n".join(f"- {c}" for c in repo_map.conventions)
                        + f"\n\nFULL PLAN:\n"
                        + "\n".join(
                            f"{n}. [{s.action}] {s.path} — {s.intent}"
                            for n, s in enumerate(plan.steps, 1)
                        )
                        + f"\n\nCHANGES APPLIED SO FAR:\n"
                        + (
                            "\n".join(f"- {c.path}: {c.summary}" for c in applied)
                            or "(none yet)"
                        )
                        + f"\n\nYOUR CURRENT STEP ({i}/{len(plan.steps)}):\n"
                        f"File:   {step.path}\n"
                        f"Action: {step.action}\n"
                        f"Intent: {step.intent}\n"
                        f"Reason: {step.reason}\n\n"
                        "Implement exactly this step now."
                    )
                ),
            ]
            messages = run_tool_loop(
                self.llm, self.write_tools, messages, self.settings.max_edit_steps
            )
            summary = last_text(messages).strip() or f"Applied: {step.intent}"
            applied.append(
                AppliedChange(path=step.path, action=step.action, summary=summary[:400])
            )
            console.ok(summary.splitlines()[0][:100])

        console.rule()
        return {"changes": applied}

    # -------------------------------------------------------------- verify --

    def verify(self, state: AgentState) -> AgentState:
        """Prove the app still works. Never trust the model's own claim."""
        console.node("verify")
        plan: Plan = state["plan"]
        repo_map: RepoMap | None = state.get("repo_map")

        commands = self._verification_commands(plan, repo_map)
        results: list[CommandResult] = []

        for command in commands:
            code, output = self.sandbox.run(command, timeout=180)
            ok = code == 0
            results.append(
                CommandResult(command=command, exit_code=code, output=output, ok=ok)
            )
            (console.ok if ok else console.fail)(f"$ {command}")
            if not ok:
                console.info(output[-600:])

        real_checks = [
            r for r in results
            if not (r.command.startswith("git status") or r.command.startswith("git diff"))
        ]
        nothing_verified = len(real_checks) == 0

        report = VerifyReport(
            passed=all(r.ok for r in results),
            results=results,
            nothing_verified=nothing_verified,
        )
        console.rule()
        return {"verification": report}

    def _verification_commands(self, plan: Plan, repo_map: RepoMap | None) -> list[str]:
        """Syntax-check every edited JS file, then run the plan's own checks.

        Filtered against an explicit allowlist with repo context.
        """
        commands: list[str] = []
        for step in plan.steps:
            if step.path.endswith((".js", ".mjs", ".cjs")):
                path = self.sandbox.root / step.path
                if path.is_file():
                    cmd = f"node --check {step.path}"
                    if cmd not in commands:
                        commands.append(cmd)

        for command in plan.verification:
            c = command.strip()
            if self._is_allowed_verify_cmd(c, repo_map) and c not in commands:
                commands.append(c)

        return commands or ["git status --short"]

    # ----------------------------------------------------------- summarise --

    def summarise(self, state: AgentState) -> AgentState:
        """Report what actually changed, grounded in the real diff."""
        console.node("summarise")

        diff_stat = self.sandbox.diff_stat()
        diff = self.sandbox.diff()[:14000]
        report: VerifyReport | None = state.get("verification")

        verification_text = "No verification was run."
        if report:
            if report.nothing_verified:
                verification_text = "Nothing was verified (no syntax checks or tests were executed)."
            else:
                verification_text = "\n".join(
                    f"{'PASS' if r.ok else 'FAIL'}  $ {r.command}" for r in report.results
                )

        messages = [
            SystemMessage(content=SUMMARY_SYSTEM),
            HumanMessage(
                content=(
                    f"USER REQUEST:\n{state['request']}\n\n"
                    f"PLAN INTERPRETATION:\n{state['plan'].interpretation}\n\n"
                    f"DIFFSTAT:\n{diff_stat}\n\n"
                    f"VERIFICATION:\n{verification_text}\n\n"
                    f"UNIFIED DIFF (may be truncated):\n{diff}"
                )
            ),
        ]
        summary = self.llm.invoke(messages).content
        summary = summary if isinstance(summary, str) else str(summary)

        print()
        print(summary)
        print()
        console.info(console.bold("Diffstat"))
        console.info(diff_stat)
        return {"summary": summary}
