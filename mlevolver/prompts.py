import re

from mlevolver.history import (
    CANDIDATE_CODE_MARKER,
    agent_visible_metrics,
    best_eval_candidate_code,
    best_eval_metrics_only,
)
from mlevolver.tokens import count_tokens

ACTIONS = ("propose_new", "debug_current", "refine_current")

ACTIONS_RENDERING_PREVIOUS_CODE = ("debug_current", "refine_current")


def renders_previous_code(action: str | None) -> bool:
    return (action or "").strip().lower() in ACTIONS_RENDERING_PREVIOUS_CODE


TITLE_MAX_TOKENS = 20
DESCRIPTION_MAX_TOKENS = 200

MEMORY_PRIMER = """Memory:
- L0: Short-term log for THIS problem (recent attempts in full, older attempts as summaries; use unfolded sections when present).
- L1: Reusable skills distilled from earlier attempts, retrieved for this round (full content below). Follow selected L1 skills as mandatory guidance.
- Iteration budget: see Iteration context in the user message."""

SKILL_PICKER_SYSTEM_PROMPT = """You are an L1 skill retrieval engine.
L1 skills are reusable lessons distilled from earlier attempts. Each carries an applicability trigger describing when it is relevant.
You are given the attempt history for this problem, the action chosen for this round, and the current symptoms. You do NOT write code; you will not be shown any.
Compare the CURRENT symptoms -- the latest attempt's outcome and terminal output -- against each candidate's title, description and applicability trigger, and prefer skills that fit the selected action.
Do not re-select a skill whose advice the latest attempts already followed without success.

Each catalog line begins with `- id=<ID>`. Use those IDs verbatim: do not add an "id" prefix and do not renumber them.
Return ONLY a JSON object: {"selected_entry_ids": ["<ID>", "<ID>"]}, or {"selected_entry_ids": []} to select nothing.
No other text or markdown."""

ACTION_SELECTOR_SYSTEM_PROMPT = """You are an action-selection engine for an iterative coding agent.
L0 is the prior attempt history for THIS problem only. You do NOT select L1 skills in this step.
You do NOT write code; you will not be shown any. Choose exactly one next action from the attempt outcomes below.

Return ONLY a JSON object:
{"action": "propose_new|debug_current|refine_current", "rationale": "brief justification", "write_skills": []}

Pay special attention to the LAST 3 attempts in full detail when deciding.

"write_skills" is INDEPENDENT of "action" -- recording a lesson does not require abandoning
the current approach, and you may record one on any iteration. Put one short topic string in
the list per skill you want written from the attempts so far, phrased as something a future
agent could look up ("stratified split fails when a class has one sample"). Use [] when this
iteration taught nothing worth keeping. There is no limit: ask for as many as the history
genuinely supports, and none when it supports none."""

ATTEMPT_RETRIEVAL_SYSTEM_PROMPT = """You are choosing which of your earlier attempts to re-read in full.

Each attempt is shown in the catalog as ONE line: the distilled outcome of that attempt.
Unfolding an attempt adds its complete record to the next prompt:
  - Action      - which of propose_new / debug_current / refine_current it was
  - Progress    - whether it set a new best, judged against every attempt before it
  - Skills      - the L1 skill ids that were in play for it
  - Reasoning   - your own reasoning at the time, in full
  - Code        - the complete candidate source, untruncated
  - Terminal    - the metrics line plus the raw compiler / runtime output, untruncated
Some fields are absent on some attempts (no reasoning was captured, no skills were used).

So the catalog tells you WHAT happened and the unfolded record tells you WHY -- unfold when
you need the source or the exact error text, not to re-read a conclusion you already have.

Respond with ONLY a JSON object: {"unfold_round_ids": ["round_1"]} or {"unfold_round_ids": []}
Do NOT output Python code or markdown fences."""

TASK_BRIEF_MAX_CHARS = 2000

_KB_PREAMBLE_END = "Here's an example to show you the syntax"
_KB_BRIEF_START = "You are given the following architecture:"
_KB_BRIEF_END = "Optimize the architecture named"
_MLE_BRIEF_START = "## Competition: DESCRIPTION.md (prepared)"
_MLE_BRIEF_END = "## Competition: data index (auto)"
_MLE_KEEP_SECTIONS = (
    "description",
    "evaluation",
    "what am i predicting",
    "overview",
    "problem statement",
    "specific objectives",
    "goal",
    "task",
)
_MLE_DROP_SECTIONS = (
    "submission file",
    "code requirements",
    "submission",
)
_TASK_BRIEF_DENY = (
    "output the new code",
    "in codeblocks",
    "name your optimized output architecture",
    "modelnew",
    "no testing code",
    "should contain a header",
    "have the following format",
    "your submission file",
    "return exactly one",
    "one fenced",
    "output exactly one",
    "must be named",
    "made through notebooks",
    "```",
)


def _flatten_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", "", text or "", flags=re.S)
    text = re.sub(r"```.*", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.replace("\xa0", " ")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _truncate_on_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    floor = int(max_chars * 0.4)
    for sep, keep in ((". ", 1), (".\n", 1), ("\n\n", 0), ("\n", 0)):
        i = cut.rfind(sep)
        if i > floor:
            return cut[: i + keep].rstrip()
    return cut.rsplit(" ", 1)[0].rstrip() + " …"


def _split_markdown_sections(body: str) -> list[tuple[str, str]]:
    parts = re.split(r"^(#{2,5})\s*(.+?)\s*$", body, flags=re.M)
    out: list[tuple[str, str]] = []
    if parts and parts[0].strip():
        out.append(("", parts[0]))
    for i in range(1, len(parts) - 2, 3):
        out.append((parts[i + 1], parts[i + 2]))
    return out


def _slice_task_brief(task_text: str) -> str:
    text = task_text or ""
    start = text.find(_KB_BRIEF_START)
    if start >= 0:
        parts: list[str] = []
        preamble_end = text.find(_KB_PREAMBLE_END)
        if 0 < preamble_end <= start:
            parts.append(text[:preamble_end].strip())
        body = text[start + len(_KB_BRIEF_START):]
        end = body.find(_KB_BRIEF_END)
        arch = (body[:end] if end >= 0 else body).strip()
        if arch:
            parts.append("Architecture to optimize:\n\n" + arch)
        return "\n\n".join(p for p in parts if p)

    start = text.find(_MLE_BRIEF_START)
    if start >= 0:
        body = text[start + len(_MLE_BRIEF_START):]
        end = body.find(_MLE_BRIEF_END)
        body = body[:end] if end >= 0 else body
        kept: list[tuple[str, str]] = []
        for heading, section in _split_markdown_sections(body):
            title = heading.strip().lower()
            if any(d in title for d in _MLE_DROP_SECTIONS):
                continue
            if heading and not any(
                k == title or title.startswith(k) for k in _MLE_KEEP_SECTIONS
            ):
                continue
            section = _flatten_markdown(section)
            if section:
                kept.append((heading.strip(), section))
        return _pack_sections(kept, TASK_BRIEF_MAX_CHARS)
    return ""


BENCHMARK_TASK_FRAMING = {
    "kernelbench": (
        "This is a KernelBench problem: a PyTorch architecture is to be made faster by "
        "replacing some or all of its operators with custom CUDA kernels, without changing "
        "what it computes. Fusing operators and algorithmic rewrites are both in scope."
    ),
    "mlebench": (
        "This is an MLE-Bench Kaggle competition: a model is trained on the provided data "
        "and scored by the competition's own metric against a held-out set."
    ),
}


def _pack_sections(sections: list[tuple[str, str]], budget: int) -> str:
    if not sections:
        return ""
    order = sorted(range(len(sections)), key=lambda i: len(sections[i][1]))
    room, out = budget, {}
    for n, i in enumerate(order):
        heading, body = sections[i]
        share = max(0, room // (len(order) - n))
        text = _truncate_on_boundary(body, max(0, share - len(heading) - 2))
        if text:
            out[i] = f"{heading}\n{text}" if heading else text
            room -= len(out[i]) + 2
    return "\n\n".join(out[i] for i in range(len(sections)) if i in out).strip()


def _tidy_ending(text: str) -> str:
    text = (text or "").rstrip()
    if not text or text[-1] in ".!?:)`”…":
        return text
    end = max(text.rfind(". "), text.rfind(".\n"))
    if end > len(text) * 0.6:
        return text[: end + 1].rstrip()
    return text + " …"


def sanitize_task_text(text: str, *, max_chars: int = TASK_BRIEF_MAX_CHARS) -> str:
    out = _tidy_ending(_truncate_on_boundary(_flatten_markdown(text), max_chars))
    if not out:
        return ""
    low = out.lower()
    return "" if any(phrase in low for phrase in _TASK_BRIEF_DENY) else out


def build_task_brief(task_text: str, *, max_chars: int = TASK_BRIEF_MAX_CHARS) -> str:
    sliced = _slice_task_brief(task_text)
    if not sliced:
        return ""
    brief = _truncate_on_boundary(_flatten_markdown(sliced), max_chars)
    brief = _tidy_ending(brief)
    if not brief:
        return ""
    low = brief.lower()
    if any(phrase in low for phrase in _TASK_BRIEF_DENY):
        return ""
    return brief


CODER_SYSTEM_PROMPT = """You are an expert engineer implementing a solution for the current benchmark task.
The action for this round is already chosen in the user message. Follow the action-specific guidelines section there.

""" + MEMORY_PRIMER + """

Output contract:
1. Return exactly ONE fenced ```python block. No prose outside the fence.
2. Optional: brief diagnosis/hypothesis as # comments at the top inside the fence only.
3. Do not use XML-style tags (<diagnosis>, <action>, <reasoning>, etc.) anywhere in your reply."""

SKILL_WRITER_SYSTEM_PROMPT = f"""You are an Expert Machine Learning Researcher reviewing experiment logs.

Your task is to extract high-density, generalizable insights by performing CONTRASTIVE ANALYSIS on the L0 logs. Do not just summarize; abstract the specific task details into generalizable CUDA/ML engineering principles and insights.

Output EXACTLY this structure:
Title: <a concise, descriptive title for this skill (max {TITLE_MAX_TOKENS} tokens)>
Description: <one concise sentence (max {DESCRIPTION_MAX_TOKENS} tokens) summarizing the details section on the same line as the "Description" heading>
Applicability Trigger: <When should the agent retrieve this memory? (need to be concise and on the same line as the "Applicability Trigger" heading)>
Details:
- **The Root Cause:** <Why exactly did the previous attempts fail at the hardware/logic level? If the attempts succeeded perfectly, state the reasons for success and the core architectural choice that made it work.>
- **The Pivot (Contrast):** <What exact change transitioned the code from failing to working, or from lower metrics to better metrics? If it was a first-try success, describe the core architectural choice that made it succeed.>
- **Generalizable Rule:** <Abstract the pivot into universal rules so that it can assist the agent in solving similar problems. Use variables like `N` or `BLOCK_SIZE` instead of hardcoded numbers.>
- **Anti-Pattern to Avoid:** <Specific coding patterns that future agents must NEVER use based on this log>

Rules:
1. Each part in the "Details" section can have 1 to 3 bullet points.
2. Do not include raw code blocks.
3. Be technically precise and concise.
4. Avoid generic "experimentation is good" statements."""

DIGEST_SYSTEM_PROMPT = """You compress ONE coding attempt from an evolving agent into a short memory line for later prompts.

Focus on: action taken, outcome (compile/correct/speedup), root error or bottleneck, and what changed vs prior context.
Do NOT extract reusable L1 skills. Do NOT output JSON or markdown fences.
Return 2-4 sentences of plain text only."""

COMPACTION_SYSTEM_PROMPT = """You create anchored compaction summaries so another coding agent can continue the work.

Do not call tools. Do not invent scores, files, or outcomes. Preserve exact paths, symbols, error strings, and metric values when known.
Do not mention the summary process or that context was compacted."""

OPENCODE_SUMMARY_TEMPLATE = """Output exactly the Markdown structure shown below and keep the section order unchanged.

## Objective
- [one or two brief sentences describing what the user/agent is trying to accomplish]

## Important Details
- [constraints/preferences, decisions and why, important facts/assumptions, exact context needed to continue, or "(none)"]

## Work State
### Completed
- [finished work, verified facts, best scores, or changes made; otherwise "(none)"]

### Active
- [current work, partial changes, or investigation state; otherwise "(none)"]

### Blocked
- [blockers, failing commands, or unknowns; otherwise "(none)"]

## Next Move
1. [immediate concrete action, or "(none)"]
2. [next action if known, or "(none)"]

## Relevant Files
- [file or directory path: why it matters, or "(none)"]

Rules:
- Keep every section, even when empty.
- Use terse bullets, not prose paragraphs.
- Preserve exact file paths, symbols, commands, error strings, URLs, identifiers, and scores when known.
- Do not mention the summary process or that context was compacted."""

OPENCODE_SUMMARY_UPDATE_INSTRUCTIONS = """The previous summary covers everything that happened before the conversation excerpt.
Construct a new summary that combines both. The previous summary is discarded after this:
anything you do not carry into the new summary is lost.

When combining:
- Carry forward objectives, constraints, user directives, decisions, and parallel workstreams
  from the previous summary even when the conversation excerpt does not mention them.
  Drop only what is finished and no longer needed.
- The conversation excerpt is more recent than the previous summary. Where they conflict,
  the conversation wins: state the corrected fact and drop the old claim.
- Add new progress, decisions, constraints, and context from the conversation.
- Move completed work from "Active" to "Completed".
- If a blocker has been resolved, update the summary to reflect that while keeping any
  details still needed to continue the work.
- Update "Objective" and "Next Move" to reflect the current work state."""

MERGING_SYSTEM_PROMPT = f"""You are an expert at consolidating reusable L1 coding skills for an evolving ML agent.

You will receive several highly similar skills from the shared skill library. Merge them into ONE
skill that preserves the useful guidance while removing redundancy.

Your merged skill MUST follow these consolidation rules:
1. **Generality** — invent a new, generic title and guidance. Remove competition names, dataset
   names, file paths, and other problem-specific literals unless they are abstract examples.
2. **Parameterization** — replace hard-coded values repeated across sources (column names, paths,
   hyperparameters, counts) with symbolic parameters (e.g. TARGET_COL, N, BLOCK_SIZE, OUTPUT_PATH).
3. **Edge-case decomposition** — if source skills disagree or apply in different regimes, do NOT
   pick one silently. Split guidance into explicit conditional bullets (when X …, when Y …).

Output EXACTLY this plain-text structure (no JSON, no markdown fences):
Title: <a concise, descriptive title for the merged skill (max {TITLE_MAX_TOKENS} tokens)>
Description: <one concise sentence (max {DESCRIPTION_MAX_TOKENS} tokens) on the same line>
Applicability Trigger: <When should the agent retrieve this memory? — concise, same line>
Details:
- **The Root Cause:** <shared failure modes or success factors abstracted across sources>
- **The Pivot (Contrast):** <what change generalizes across the merged skills>
- **Generalizable Rule:** <actionable rules using symbolic parameters, not literals>
- **Anti-Pattern to Avoid:** <patterns to avoid, merged from all sources>

Rules:
1. Each Details subsection may have 1–3 bullet points.
2. Do not include raw code blocks.
3. Be technically precise; merge overlapping advice instead of repeating it.
4. Do not invent facts absent from the source skills."""

PROMOTER_SYSTEM_PROMPT = """You are an L2 standing-rule promoter.

L1 skills are lessons distilled from this task's earlier attempts. Most are situational:
the retrieval step selects one only when the current symptoms match it. A few would help
most remaining attempts on this task, whatever goes wrong next. Only those belong in L2.
A conditional skill ("when X, do Y") qualifies as long as following it would help most
remaining attempts.

A promoted rule is added to the prompt of EVERY remaining attempt, relevant or not, and
it leaves the retrieval catalog permanently. That is the cost of promoting it. Promote a
skill only if following it would help most remaining attempts.

Each candidate carries two usage figures:
  picked M/N   -- the skill was offered to the retrieval step on N rounds and selected on
                  M of them. A high ratio means it kept being judged relevant; a low one
                  means it was usually passed over.
  new_bests=K  -- it was in play on K rounds that improved the best result so far. That is
                  evidence the skill was present when the solution improved, not proof
                  that it caused the improvement.

A high picked ratio with new_bests=0 means "often judged relevant, never present when
anything improved" -- that is not grounds for promotion.

Promote nothing unless the evidence is there.
Do not propose a restatement of a rule that is already standing.

Return ONLY a JSON object: {"promote_entry_ids": [], "rationale": "one sentence"}
No other text or markdown."""


def build_opencode_compaction_prompt(*, previous_summary: str | None, context_chunks: list[str]) -> str:
    body = "\n\n".join(chunk.strip() for chunk in context_chunks if chunk and chunk.strip())
    conversation = (
        "Here is the conversation so far:\n\n"
        f"<conversation>\n{body or '(empty)'}\n</conversation>"
    )
    if not (previous_summary or "").strip():
        return "\n\n".join(
            [
                conversation,
                "Create a new anchored summary from the conversation history in the "
                "tags above so another coding agent can continue the work.",
                OPENCODE_SUMMARY_TEMPLATE,
            ]
        )
    return "\n\n".join(
        [
            conversation,
            "Here is the summary of the conversation before the above:\n\n"
            f"<previous-summary>\n{previous_summary.strip()}\n</previous-summary>",
            OPENCODE_SUMMARY_UPDATE_INSTRUCTIONS,
            OPENCODE_SUMMARY_TEMPLATE,
        ]
    )


def build_compaction_user_message(*, previous_summary: str, attempts_since: str, previous_tail: str = "") -> str:
    return build_opencode_compaction_prompt(
        previous_summary=previous_summary,
        context_chunks=[previous_tail, attempts_since],
    )


def build_digest_user_message(
    *,
    attempt_id: str,
    iteration: int,
    action: str,
    metrics: dict,
    action_rationale: str | None,
    terminal_excerpt: str,
    code_excerpt: str,
    reasoning_excerpt: str | None,
) -> str:
    rationale = (action_rationale or "").strip() or "(none)"
    reasoning = (reasoning_excerpt or "").strip() or "(none)"
    return (
        f"round_id={attempt_id}\n"
        f"attempt={iteration}\n"
        f"action={action}\n"
        f"metrics={agent_visible_metrics(metrics)}\n"
        f"action_selector_rationale={rationale}\n\n"
        f"Reasoning excerpt:\n{reasoning}\n\n"
        f"Code excerpt:\n{code_excerpt or '(no code)'}\n\n"
        f"Terminal excerpt:\n{terminal_excerpt or '(no terminal)'}"
    )


def build_skill_writer_user_message(history_log: str) -> str:
    return (
        "Here is the raw experiment log (L0):\n\n"
        f"{history_log}\n\n"
        "Perform a contrastive analysis on this log and extract exactly one high-density L1 memory entry.\n"
        "You MUST strictly adhere to the exact output structure (Title, Description, Applicability Trigger, Details) "
        "and the rules defined in your system instructions."
    )


def get_action_definitions_text() -> str:
    return "\n".join(
        [
            "- propose_new: Propose first solution in the first round or abandon the current approach and write a fresh implementation. Use this when the approach is fundamentally flawed, the same issue persists, or progress stalls. In particular, choose propose_new after either: 3 consecutive failed debug_current attempts after the current proposal or 3 consecutive failed refine_current attempts where correctness is preserved but the target metric does not improve (p.s., once there is a propose_new action, the consecutive count resets). If the previous action was propose_new, you should not choose propose_new again unless the previous proposal is fundamentally flawed. You should choose to debug or refine first. The new solution should rethink the strategy, not merely patch the existing code.",
            "- debug_current: Fix the latest implementation when it fails to compile, crashes, times out unexpectedly, violates constraints, or produces incorrect outputs. Preserve the core method when it still seems viable.",
            "- refine_current: Improve the latest implementation when it is correct and runs successfully but needs better performance on the target metric. Optimize without sacrificing correctness.",
        ]
    )


def get_action_definition(action: str) -> str:
    wanted = f"- {(action or '').strip().lower()}:"
    for line in get_action_definitions_text().splitlines():
        if line.startswith(wanted):
            return line
    return ""


def get_action_guidelines(action: str) -> str:
    action_norm = action.strip().lower()
    if action_norm == "propose_new":
        return "\n".join(
            [
                "## Solution sketch guideline (propose_new)",
                "- Write a step by step plan describing a **new** approach (as comments inside the code fence if you include a sketch).",
                "- Do not reuse the same model stack, feature recipe, or data pipeline from recent failed/flat L0 rounds unless you change it materially.",
                "- If this round was selected because the last 3 attempts had no score progress, treat prior code as a dead end—start from a different architecture or method family.",
                "- Do not suggest exploratory data analysis; implement directly.",
                "- Produce one complete, runnable implementation that writes a valid `submission.csv` or python script.",
            ]
        )
    if action_norm == "debug_current":
        return "\n".join(
            [
                "## Bugfix sketch guideline (debug_current)",
                "- Write a step by step plan on how to fix the issue shown in the previous code and terminal output.",
                "- Keep the core algorithm/method when possible; fix compile, runtime, or correctness bugs.",
                "- Do not install packages; use only what is available in the environment.",
                "- Produce one complete, runnable fixed implementation.",
            ]
        )
    if action_norm == "refine_current":
        return "\n".join(
            [
                "## Improvement sketch guideline (refine_current)",
                "- Write a step by step plan on a targeted performance improvement over the last correct solution.",
                "- Build on the previous working code; do not break correctness.",
                "- Focus on improving the score or metric of the challenge/task (e.g., mlebench_score, speedup); keep submission schema valid.",
                "- Produce one complete, runnable optimized implementation.",
            ]
        )
    return f"## Action\nUnknown action `{action}`; follow the task and evaluation feedback."


def build_action_selector_user_message(
    *,
    task: str,
    digest_summary: str,
    recent_attempts: str,
    context: str = "truncation",
    compaction_block: str = "",
) -> str:
    defs = get_action_definitions_text()
    folding = context == "folding"
    if context == "compaction" and compaction_block.strip():
        return "\n\n".join(
            [
                "## Stage: action selection",
                "Choose the single best next action using the compression summary and microcompacted history.",
                "Weight the most recent full-detail attempts most heavily.",
                "",
                compaction_block.strip(),
                "",
                "## Action definitions",
                defs,
                "",
                "## Instruction",
                'Return JSON only: {"action": "...", "rationale": "...", "write_skills": []}',
            ]
        )
    sections = [
        "## Stage: action selection",
        "Choose the single best next action. Weight the **last 3 attempts** most heavily.",
        "Each round below carries its own Progress verdict; use it, do not recompute it.",
        "",
        "## Task",
        task.strip(),
    ]
    if folding:
        sections.extend(
            [
                "",
                "## L0 summary (all prior attempts)",
                digest_summary.strip() or "(none yet)",
            ]
        )
    if not (folding and not recent_attempts.strip()):
        sections.extend(
            [
                "",
                "## Attempt history (outcomes only — no source code)",
                recent_attempts.strip() or "(no prior attempts yet)",
            ]
        )
    sections.extend(
        [
            "",
            "## Action definitions",
            defs,
            "",
            "## Instruction",
            'Return JSON only: {"action": "...", "rationale": "...", "write_skills": []}',
        ]
    )
    return "\n\n".join(sections)


def build_skill_catalog(
    skills: list[dict[str, str]],
    usage: dict[str, dict[str, int]] | None = None,
) -> str:
    if not skills:
        return "(no L1 skills yet)"
    lines: list[str] = []
    for skill in skills:
        skill_id = (skill.get("entry_id") or "").strip()
        title = (skill.get("title") or "").strip()
        description = (skill.get("description") or "").strip()
        trigger = (skill.get("trigger") or "").strip()
        challenge = (skill.get("source") or "").strip()
        challenge_part = f" | challenge={challenge}" if challenge else ""
        usage_part = ""
        if usage is not None:
            stats = usage.get(skill_id) or {}
            usage_part = (
                f" | picked {int(stats.get('selections', 0))}/{int(stats.get('offers', 0))}"
                f" | new_bests={int(stats.get('new_bests', 0))}"
            )
        lines.append(
            f"- id={skill_id}{challenge_part} | title={title} | description={description} | trigger={trigger}"
            f"{usage_part}"
        )
    return "\n".join(lines)


def build_selected_skills_section(skills: list[dict[str, str]], *, budget_tokens: int | None = None) -> str:
    return render_selected_skills_section(skills, budget_tokens=budget_tokens)[0]


def render_selected_skills_section(
    skills: list[dict[str, str]],
    *,
    budget_tokens: int | None = None,
    max_skills: int | None = None,
) -> tuple[str, int]:
    if not skills:
        return "(none selected)", 0
    lines: list[str] = []
    used = 0
    dropped = 0
    kept = 0
    for i, skill in enumerate(skills, start=1):
        if max_skills is not None and kept >= max(1, int(max_skills)):
            dropped = len(skills) - i + 1
            break
        skill_id = (skill.get("entry_id") or "").strip()
        title = (skill.get("title") or skill.get("description") or "").strip()
        challenge = (skill.get("source") or "").strip()
        content = (skill.get("content") or "").strip()
        challenge_suffix = f" | challenge={challenge}" if challenge else ""
        block = f"[{i}] id={skill_id} title={title}{challenge_suffix}"
        if content:
            block = f"{block}\n{content}"
        if budget_tokens is not None:
            cost = count_tokens(block)
            if lines and used + cost > int(budget_tokens):
                dropped = len(skills) - i + 1
                break
            used += cost
        lines.append(block)
        lines.append("")
        kept += 1
    if dropped:
        lines.append(
            f"({dropped} further selected skill(s) omitted: the remaining ones did not fit"
            " the prompt budget. They are still in the catalog and can be selected again.)"
        )
    return "\n".join(lines).strip(), kept


def build_promoter_user_message(
    *,
    task: str,
    iteration_context: str,
    best_eval_feedback: str,
    skill_catalog: str,
    context: str = "truncation",
    compaction_block: str = "",
    standing_titles: str = "",
    attempt_history: str = "",
    skill_ledger: str = "",
    last_decisions: str = "",
) -> str:
    sections: list[str] = ["## Stage: L2 standing-rule promotion"]
    if context == "compaction" and compaction_block.strip():
        sections.append(compaction_block.strip())
    else:
        sections.append(f"## Task\n{task.strip()}")
        sections.append(
            "## Attempt history (outcomes only — no source code)\n"
            + (attempt_history.strip() or "(no prior attempts yet)")
        )
    if skill_ledger.strip():
        sections.append("## Skills used per round\n" + skill_ledger.strip())
    sections.append(f"## Progress\n{iteration_context.strip()}")
    sections.append(
        "## Best so far (metrics only)\n" + best_eval_metrics_only(best_eval_feedback)
    )
    sections.append(
        "## Candidates for promotion\n" + (skill_catalog.strip() or "(no L1 skills yet)")
    )
    if standing_titles and standing_titles.strip():
        sections.append(standing_titles.strip())
    if last_decisions.strip():
        sections.append(last_decisions.strip())
    sections.append(
        "## Instruction\n"
        "Promote a skill only if following it on EVERY remaining attempt for this task "
        "would be right.\n"
        'Return JSON only: {"promote_entry_ids": [], "rationale": "..."}'
    )
    return "\n\n".join(sections)


def build_skill_picker_user_message(
    *,
    task: str,
    iteration_context: str,
    best_eval_feedback: str,
    max_skills: int,
    skill_catalog: str,
    action: str | None = None,
    context: str = "truncation",
    compaction_block: str = "",
    standing_titles: str = "",
    attempt_history: str = "",
) -> str:
    sections: list[str] = [
        "## Stage: L1 skill selection",
        f"Select up to {max_skills} skill IDs from the catalog below.",
    ]
    if action:
        action = action.strip().lower()
        sections.append(f"\n## Selected action this round: {action}")
        definition = get_action_definition(action)
        if definition:
            sections.append(definition)
    if standing_titles and standing_titles.strip():
        sections.append(standing_titles.strip())
    if context == "compaction" and compaction_block.strip():
        sections.append(compaction_block.strip())
    else:
        sections.append(f"## Task\n{task.strip()}")
        sections.append(
            "## Attempt history (outcomes only — no source code)\n"
            + (attempt_history.strip() or "(no prior attempts yet)")
        )
    sections.append(f"## Iteration context\n{iteration_context.strip()}")
    sections.append(
        "## Best so far (metrics only)\n" + best_eval_metrics_only(best_eval_feedback)
    )
    sections.append(
        "## L1 skill catalog (all active skills — metadata only)\n"
        + (skill_catalog.strip() or "(no L1 skills yet)")
    )
    sections.append(
        "## Instruction\n"
        'Return JSON only: {"selected_entry_ids": ["<ID>", "<ID>"]} -- the IDs exactly as '
        'they appear after "id=" in the catalog above, with no "id" prefix. '
        'Use {"selected_entry_ids": []} to select nothing.'
    )
    return "\n\n".join(sections)


_ATTEMPT_CODE_OPEN = "\nCode:\n"
_ATTEMPT_CODE_CLOSE = "\n\nTerminal:\n"
CODER_CODE_DEDUP_BEST_LABEL = "the best solution"


def coder_code_pointer(label: str) -> str:
    return f"(code identical to {label} above — not repeated)"


class CoderCodeDedup:
    def __init__(self, history: list | None) -> None:
        self.seen: dict[str, str] = {}
        self._ids_by_code: dict[str, list[str]] = {}
        for attempt in history or ():
            code = str((attempt or {}).get("code") or "").strip()
            if code:
                self._ids_by_code.setdefault(code, []).append(
                    str(attempt.get("attempt_id") or "an earlier attempt")
                )
        self._codes = sorted(self._ids_by_code, key=len, reverse=True)

    @staticmethod
    def _worth(code: str, label: str) -> bool:
        return len(coder_code_pointer(label)) < len(code)

    def best(self, best_eval_feedback: str) -> str:
        code = best_eval_candidate_code(best_eval_feedback)
        if not code:
            return best_eval_feedback
        first = self.seen.get(code)
        if first is None:
            self.seen[code] = CODER_CODE_DEDUP_BEST_LABEL
            return best_eval_feedback
        if not self._worth(code, first):
            return best_eval_feedback
        text = (best_eval_feedback or "").strip()
        head = text[: text.find(CANDIDATE_CODE_MARKER) + len(CANDIDATE_CODE_MARKER)]
        return head + coder_code_pointer(first)

    def _attempt_label(self, text: str, at: int, code: str) -> str:
        ids = self._ids_by_code[code]
        best_pos, best_id = -1, ids[-1]
        for attempt_id in ids:
            pos = text.rfind(f"### {attempt_id}\n", 0, at)
            if pos > best_pos:
                best_pos, best_id = pos, attempt_id
        return best_id

    def attempts_block(self, text: str | None) -> str | None:
        if not text or not self._codes:
            return text
        out: list[str] = []
        pos = 0
        at = text.find(_ATTEMPT_CODE_OPEN)
        while at >= 0:
            start = at + len(_ATTEMPT_CODE_OPEN)
            code = next(
                (c for c in self._codes if text.startswith(c + _ATTEMPT_CODE_CLOSE, start)), None
            )
            if code is None:
                at = text.find(_ATTEMPT_CODE_OPEN, start)
                continue
            first = self.seen.get(code)
            if first is None:
                self.seen[code] = self._attempt_label(text, at, code)
            elif self._worth(code, first):
                out.append(text[pos:start])
                out.append(coder_code_pointer(first))
                pos = start + len(code)
            at = text.find(_ATTEMPT_CODE_OPEN, start + len(code))
        out.append(text[pos:])
        return "".join(out)

    def previous(self, code: str | None) -> str | None:
        stripped = (code or "").strip()
        first = self.seen.get(stripped) if stripped else None
        if first is None or not self._worth(stripped, first):
            return None
        return coder_code_pointer(first)


def build_coder_user_prompt(
    *,
    action: str,
    history: list,
    task: str,
    iteration_context: str,
    best_eval_feedback: str,
    recent_attempts: str,
    digest_catalog: str,
    selected_skills: str,
    closing_instruction: str,
    standing_rules: str = "",
    previous_code: str | None = None,
    previous_terminal: str | None = None,
    previous_code_same_as_best: bool = False,
    unfolded_attempts: str | None = None,
    context: str = "truncation",
    compaction_block: str = "",
) -> str:
    folding = context == "folding"
    compaction = context == "compaction" and bool(compaction_block.strip())
    dedup = CoderCodeDedup(history)
    best_code = best_eval_candidate_code(best_eval_feedback)
    if compaction:
        compaction_block = dedup.attempts_block(compaction_block)
    best_eval_feedback = dedup.best(best_eval_feedback)
    if folding:
        unfolded_attempts = dedup.attempts_block(unfolded_attempts)
    elif not compaction:
        recent_attempts = dedup.attempts_block(recent_attempts)
    sections = [
        "## Stage: implement solution",
        "",
    ]
    if compaction:
        sections.extend(
            [
                compaction_block.strip(),
                "",
                "## Iteration context",
                iteration_context.strip(),
                "",
                "## Best evaluation feedback",
                best_eval_feedback.strip() or "(none yet)",
            ]
        )
    elif folding:
        sections.extend(
            [
                "## Task",
                task.strip(),
                "",
                "## Iteration context",
                iteration_context.strip(),
                "",
                "## Best evaluation feedback",
                best_eval_feedback.strip() or "(none yet)",
                "",
                "## L0 attempt catalog (every attempt, folded to one line)",
                digest_catalog.strip() or "(no prior attempts yet)",
            ]
        )
        if unfolded_attempts and unfolded_attempts.strip():
            sections.extend(
                [
                    "",
                    "## L0 unfolded attempts (full detail, requested by you)",
                    unfolded_attempts.strip(),
                ]
            )
    else:
        sections.extend(
            [
                "## Task",
                task.strip(),
                "",
                "## Iteration context",
                iteration_context.strip(),
                "",
                "## Best evaluation feedback",
                best_eval_feedback.strip() or "(none yet)",
                "",
                "## L0 recent attempts (full detail)",
                recent_attempts.strip() or "(no prior attempts yet)",
            ]
        )
    sections.extend(
        [
            "",
            "## Selected L1 skills (full content)",
            selected_skills.strip() or "(none selected)",
        ]
    )
    if standing_rules.strip():
        sections.extend(["", standing_rules.strip()])
    sections.extend(
        [
            "",
            f"Selected action: **{action.strip().lower()}**",
            get_action_guidelines(action),
        ]
    )
    wants_previous_code = renders_previous_code(action)
    heading = (
        "## Previous (buggy) implementation"
        if action.strip().lower() == "debug_current"
        else "## Previous solution (correct baseline)"
    )
    if wants_previous_code and previous_code:
        pointer = dedup.previous(previous_code)
        sections.extend(["", heading, pointer or previous_code.strip()])
        if previous_terminal and action.strip().lower() == "debug_current":
            sections.extend(
                [
                    "",
                    "## Execution output",
                    f"```\n{previous_terminal.strip()}\n```",
                ]
            )
    elif wants_previous_code and previous_code_same_as_best:
        first = dedup.seen.get(best_code) if best_code else None
        if first is not None and first != CODER_CODE_DEDUP_BEST_LABEL:
            sections.extend(["", heading, coder_code_pointer(first)])
        else:
            sections.extend(
                ["", heading, "(identical to the best snapshot above — not repeated)"]
            )
    sections.extend(["", "## Output instruction", closing_instruction.strip()])
    return "\n\n".join(sections)


def build_attempt_retrieval_user_message(
    *,
    catalog: str,
    action: str,
    task_identity: str = "",
    task_brief: str = "",
    action_rationale: str | None = None,
    latest_result: str = "",
    budget_attempts: int | None = None,
) -> str:
    lines = [
        "## Stage: choose which past attempts to re-read",
        "",
        "You are selecting earlier attempts to load in FULL for the implementation step "
        "that follows. You are NOT writing a solution here and none is accepted.",
        "",
    ]
    if task_identity and task_identity.strip():
        lines.append(f"Working on: {task_identity.strip()}")
    lines.append(f"Action chosen for this round: {(action or '(unknown)').strip()}")
    if action_rationale and action_rationale.strip():
        lines.append(f"Why: {action_rationale.strip()}")
    if latest_result and latest_result.strip():
        lines.append(f"Latest attempt result: {latest_result.strip()}")
    if budget_attempts is not None:
        lines.append(
            f"Budget: roughly {max(0, int(budget_attempts))} attempt(s) fit in full this "
            "iteration. Ask for what you need -- anything that does not fit is named back "
            "to you and can be requested again next iteration."
        )
    if task_brief and task_brief.strip():
        lines.extend(["", "## Task", task_brief.strip()])
    lines.extend(
        [
            "",
            "## Attempt catalog (every attempt so far, folded to one line)",
            catalog.strip() or "(no prior attempts yet)",
            "",
            "If the catalog alone is enough to choose your next move, ask for nothing.",
            "Admission order when more is requested than fits: best-scoring first, then "
            "most recent.",
            "",
            'Respond with JSON only: {"unfold_round_ids": ["round_1"]} '
            'or {"unfold_round_ids": []}',
        ]
    )
    return "\n".join(lines)


def build_coder_final_user_appendix(*, after_retrieval: bool = False) -> str:
    retrieval_note = "Preflight is complete. " if after_retrieval else ""
    return (
        "\n\n## Stage: final implementation\n"
        f"{retrieval_note}Output exactly ONE fenced ```python block with a complete solution."
    )


def build_merging_user_message(skills: list[dict[str, str]]) -> str:
    blocks: list[str] = []
    for skill in skills:
        blocks.append(
            "\n".join(
                [
                    f"entry_id: {skill.get('entry_id', '')}",
                    f"title: {skill.get('title', '')}",
                    f"description: {skill.get('description', '')}",
                    f"trigger: {skill.get('trigger', '')}",
                    "",
                    str(skill.get("content", "")).strip() or "(empty)",
                ]
            )
        )
    body = "\n---\n\n".join(blocks)
    return (
        "Merge the following similar L1 skills into ONE consolidated skill.\n\n"
        f"{body}\n\n"
        "Return only the merged skill text in the required Title/Description/Trigger/Details format."
    )
