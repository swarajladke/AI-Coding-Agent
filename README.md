# AI Coding Agent

An autonomous coding agent that takes a one-line product request, explores an
unfamiliar repository, writes a plan, implements the change, verifies it, and
reports what it did.

Built with **Python 3.11+**, **LangGraph**, and any tool-calling model served
through **OpenRouter**.

```bash
python -m agent "Improve the application so users can better organise and search their notes." \
  --repo ../node-easy-notes-app
```

The agent contains **no knowledge of notes, tags, search, Express or MongoDB**.
Grep the source for those words and you will not find them outside this README.
Everything domain-specific is discovered at runtime, which is what lets the same
command handle a request it has never seen on a repository it has never seen.

---

## Quickstart

```bash
# 1. Agent
git clone <this-repo> && cd notes-coding-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your OPENROUTER_API_KEY

# 2. Target application
git clone https://github.com/callicoder/node-easy-notes-app ../node-easy-notes-app

# 3. Run
python -m agent "Improve the application so users can better organise and search their notes." \
  --repo ../node-easy-notes-app

# 4. Review
cd ../node-easy-notes-app && git diff
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | *(required)* | Key from <https://openrouter.ai/keys> |
| `AGENT_MODEL` | `deepseek/deepseek-chat-v3-0324` | Any OpenRouter slug with tool-calling |

---

## Architecture

```
USER REQUEST (one sentence)
      │
      ▼
┌───────────┐   read-only tools: list_tree, read_file, search_code
│  EXPLORE  │   progressive disclosure, never a bulk read
└───────────┘   → RepoMap (stack, entrypoint, key files, conventions)
      │
      ▼
┌───────────┐   structured output (3-tier fallback ladder), no tools
│   PLAN    │   → Plan (interpretation, ordered steps, verification, risks)
└───────────┘   printed in full before a single byte is written
      │
      ▼
┌───────────┐   one plan step at a time, fresh context per step
│   EDIT    │◄─┐ read → patch → node --check
└───────────┘  │
      │        │
      ▼        │
┌───────────┐  │ deterministic commands filtered through explicit allowlist
│  VERIFY   │──┘ failures re-enter EDIT with the raw error attached
└───────────┘   (bounded: max 2 repair attempts)
      │
      ▼
┌───────────┐   grounded in the real `git diff`
│ SUMMARISE │
└───────────┘
```

### Why a state machine instead of one ReAct loop

A single loop with six tools would finish this task. It was rejected for three
reasons:

1. **The plan becomes an artifact.** It is generated, validated against a
   Pydantic schema, and printed *before* the edit tools are even reachable. A
   reviewer can read the agent's intent and stop it. A monolithic loop decides
   and acts in the same breath.
2. **Repair is bounded, not emergent.** `verify → edit` is an explicit edge with
   a counter. A ReAct agent that hits an error retries until its context or your
   budget runs out, with no natural stopping point.
3. **Least privilege per phase.** The explore node is handed *read-only tools*.
   It is structurally incapable of modifying the repository before a plan
   exists — a property enforced by wiring, not by prompt discipline.

### Typed state

Every node boundary is a validated Pydantic model, so nodes consume data rather
than re-parsing prose:

```python
class AgentState(TypedDict, total=False):
    request: str
    repo_path: str
    repo_map: RepoMap | None                    # explore  →
    plan: Plan | None                           # plan     →
    changes: Annotated[list[AppliedChange], _extend]
    verification: VerifyReport | None           # verify   →
    repair_attempts: int
    summary: str | None
```

### Layout

```
agent/
  __main__.py   CLI entrypoint
  graph.py      LangGraph wiring and the repair edge
  nodes.py      the five node implementations
  tools.py      the six tools, split into read-only and write sets
  sandbox.py    path jail, command allowlist, patching, git — the trust boundary
  models.py     typed state and structured-output schemas
  prompts.py    role prompts (deliberately task-agnostic)
  llm.py        OpenRouter client + reusable tool loop + 3-tier structured ladder
  console.py    streaming terminal output
```

---

## Agent workflow

**1. Explore** — A read-only ReAct loop with a step budget. The model drives its
own investigation, then a final structured call distils everything into a
`RepoMap`: language, framework, entrypoint, architecture, key files with
relevance notes, style conventions, and whether tests exist.

**2. Plan** — No tools. Takes the request plus the `RepoMap` and emits a `Plan`
with an interpretation, an approach, ordered `PlanStep`s naming real paths,
verification commands, and risks. Vague requests are resolved here — the agent
picks a reasonable interpretation and justifies it rather than asking questions.

**3. Edit** — Each step runs in its own fresh context containing the full plan,
the conventions from exploration, and a summary of prior steps. This keeps
attention on one file at a time while preserving continuity. The prompt forces
`read_file` before every edit and prefers `apply_patch` over `write_file`.

**4. Verify** — Deterministic, never the model's self-assessment. `node --check`
runs on every edited JS file, then plan-supplied commands are filtered through
a strict allowlist (`node --check *`, `npm test`, `npm run lint`, `git status *`, `git diff *`).
`npm test` and `npm run lint` are only permitted if non-placeholder scripts exist in `package.json`.
If no syntax check or test commands are run, `VerifyReport.nothing_verified` is set and reported.
Failures route back to `edit` with the raw stderr attached.

**5. Summarise** — Grounded in the actual `git diff` and the real pass/fail
record, so the report describes what happened rather than what was intended.

---

## How the repository is explored

**Progressive disclosure.** The agent is instructed to spend tokens in
increasing order of cost:

1. `list_tree(max_depth=2)` — the shape of the project
2. Read the manifest and README — stack, scripts, dependencies, entrypoint
3. `search_code(pattern)` — locate the symbols the request implies
4. `read_file(path, start, end)` — only the files those searches point to

It never bulk-loads the repository. On the target app this typically means ~6–8
tool calls to arrive at the model, controller, and routes — found by searching
for route registrations and schema definitions, not by guessing filenames.

**Noise elimination happens in the sandbox, not the prompt.** `node_modules`,
`.git`, `dist`, lockfiles and binary assets are filtered by `sandbox.py`, so the
model cannot waste its budget on them even if it tries.

**Conventions are captured as first-class data.** `RepoMap.conventions` records
module system, quoting, error-handling shape and naming, and is injected into
every edit prompt. This is why the diff reads like the original author wrote it.

---

## Tools

| Tool | Phase | Notes |
| --- | --- | --- |
| `list_tree(subdir, max_depth)` | read | Excludes noise dirs; capped output |
| `read_file(path, start, end)` | read | Line-numbered; range-friendly |
| `search_code(pattern, glob)` | read | Substring hits as `path:line: text` |
| `write_file(path, content)` | write | New files only, by convention |
| `apply_patch(path, old_str, new_str)` | write | Exact match; **refuses ambiguous matches** |
| `run_command(command, timeout)` | write | Allowlist: `node`, `npm`, `npx`, `git` |

Two details worth calling out:

- **`apply_patch` refuses ambiguity.** If `old_str` matches zero times it says
  so; if it matches more than once it refuses and asks for more context. Silent
  wrong-site edits are the most dangerous failure mode for a coding agent, and
  this closes it.
- **Errors are returned, not raised.** Tools hand failures back as text so the
  model can read and correct them. A bad patch costs one turn, not a crash.

### Sandbox

`sandbox.py` is the single trust boundary — one file to audit:

- Every path is resolved and asserted to be inside `repo_path`. `..` traversal
  and outside-root absolute paths are rejected **after** symlink resolution.
- Commands run via `subprocess` in **argv form with no shell**, filtered through
  an executable allowlist. No interpolation, no pipes, no redirection.
- Read and write sizes are capped.

---

## Assumptions

- The target repository is a git checkout, so `git diff` is the source of truth
  for reporting and `git checkout .` is a one-command rollback.
- The chosen model supports tool calling. Structured output falls back through
  a three-tier ladder (native → json_mode with schema instructions → plain invoke + JSON extraction).
- The request is implementable within the existing architecture. This agent
  extends codebases; it is not a greenfield scaffolder.
- No running database is required to verify. Verification is deliberately
  static-first so the agent works on a laptop with nothing else booted.

## Trade-offs

| Decision | Gained | Given up |
| --- | --- | --- |
| String patching, not AST rewriting | Language-agnostic, tiny dependency tree | No semantic guarantees; tree-sitter would be better at scale |
| Smoke-level verification | Runs anywhere, fast, no services | Not proof of correctness — the target repo ships no tests |
| Repair capped at 2 attempts | Bounded cost, honest failure reporting | Gives up on bugs a human would solve on attempt three |
| One file per edit step | Focused attention, reviewable diffs | Weak at sweeping cross-file refactors |
| Sequential nodes, no parallelism | Simple, debuggable, deterministic | Slower than parallel file edits |
| Plan is auto-approved | Fully autonomous, matches the brief | A human-in-the-loop gate would be safer in production |
| Substring search, not ripgrep | Zero external binary dependency | Slower on very large repositories |

### Known limitations

- Very large repositories will strain the explore budget; a persistent index
  would be the next investment.
- No cross-run memory. Each invocation starts cold.
- The repair loop cannot fix environmental failures, and is prompted to say so
  rather than mangle application logic to work around a missing service.
- The plan node can propose redundant steps that duplicate framework defaults
  (for example, proposing manual index initialization when the framework handles auto-indexing on connection).
- Static verification cannot catch semantic errors such as route shadowing
  (for example, registering `GET /notes/archived` after `GET /notes/:noteId`, which passes `node --check` syntactically but causes Express to match `/notes/archived` with `:noteId="archived"` and fail with a Mongoose `CastError`).

---

## Generalising to new requests

The follow-up interview will hand this agent a new product request. Three design
choices make that a non-event:

1. **Zero task-specific code.** No hardcoded filenames, no keyword branches, no
   templates. `prompts.py` describes the agent's *role*; the request arrives as
   an argv string.
2. **Understanding is rebuilt every run.** The `RepoMap` is derived fresh, so the
   agent adapts to a repository that its own previous run just changed.
3. **Verification is derived, not fixed.** Syntax checks are computed from the
   files the plan touches, and the rest come from the plan itself.

Other requests this handles unchanged:

```bash
python -m agent "Add pagination to the notes listing endpoint." --repo ../node-easy-notes-app
python -m agent "Let users archive notes instead of deleting them." --repo ../node-easy-notes-app
python -m agent "Add request validation and consistent error responses." --repo ../node-easy-notes-app
```

---

## Demo recording

📹 **[2-minute demo](TODO: PASTE_YOUR_GOOGLE_DRIVE_LINK_HERE)**

---

## Target repository result

Run against <https://github.com/callicoder/node-easy-notes-app> with the request
*"Improve the application so users can better organise and search their notes"*,
the agent's output is linked here:

**Modified application:** <https://github.com/swarajladke/AI-Coding-Agent>
