import json
import re
from collections.abc import Callable
from typing import Any

from mlevolver.context.truncation import select_recent_attempts
from mlevolver.history import Attempt, build_skill_ledger, render_attempts_full
from mlevolver.llm import LLMUnavailableError
from mlevolver.parsing import parse_promoter_response
from mlevolver.prompts import build_promoter_user_message, build_skill_catalog
from mlevolver.recorder import append_jsonl, read_jsonl, utc_now, write_text
from mlevolver.skills.library import STANDING_RULE_TIER, SkillLibrary
from mlevolver.tokens import budget_from_assembled, count_prompt_tokens, prompt_token_cap, shrink_block_to_cap

RULES_FILE = "rules.jsonl"
PROMOTIONS_FILE = "promotions.jsonl"

PROMOTE_EVERY = 5
MIN_NEW_BESTS = 1
STANDING_RULE_LIMIT = 20

STANDING_RULES_HEADING = "## L2: Standing rules (always apply)"

_RULE_HEADINGS = ("generalizable rule", "anti-pattern to avoid")
_SECTION_HEADINGS = ("root cause", "pivot", "generalizable rule", "anti-pattern")
_UNICODE_DASHES = re.compile(r"[‐-―−﹘﹣－]")
_DETAIL_BULLET = re.compile(r"^(\s*)[-*]\s*\*{0,2}([^:*]+?)\*{0,2}\s*:\s*(.*)$")
_LIST_MARKER = re.compile(r"^\s*[-*+]\s+")


def _split_detail_bullets(content: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    current: tuple[str, list[str]] | None = None
    current_indent = -1
    for line in (content or "").splitlines():
        match = _DETAIL_BULLET.match(line)
        heading = _UNICODE_DASHES.sub("-", match.group(2).strip()).casefold() if match else ""
        indent = len(match.group(1).expandtabs()) if match else 0
        nested = (
            match is not None
            and current is not None
            and indent > current_indent
            and not any(k in heading for k in _SECTION_HEADINGS)
        )
        if match and not nested:
            if current is not None:
                out.append((current[0], "\n".join(current[1]).strip()))
            current = (heading, [match.group(3).strip().lstrip("*").strip()])
            current_indent = indent
        elif current is not None:
            if line.strip() and not line.lstrip().startswith(("Title:", "Description:")):
                current[1].append(line.strip())
            else:
                out.append((current[0], "\n".join(current[1]).strip()))
                current = None
    if current is not None:
        out.append((current[0], "\n".join(current[1]).strip()))
    return out


def render_rule_bullets(skill: dict[str, Any]) -> str:
    content = str(skill.get("content") or "").strip()
    kept = [
        (heading, body)
        for heading, body in _split_detail_bullets(content)
        if any(heading.startswith(k) or k in heading for k in _RULE_HEADINGS) and body
    ]
    if not kept:
        return content
    lines: list[str] = []
    for heading, body in kept:
        label = "Rule" if "generalizable" in heading else "Avoid"
        lines.append(f"- {label}: {_LIST_MARKER.sub('', body.strip())}")
    return "\n".join(x for x in lines if x).strip()


def is_extractable(skill: dict[str, Any]) -> bool:
    content = str(skill.get("content") or "").strip()
    if not content:
        return False
    return render_rule_bullets(skill).strip() != content


def load_standing_rules(library: SkillLibrary) -> list[dict[str, Any]]:
    return read_jsonl(library.directory / RULES_FILE)


def save_standing_rules(library: SkillLibrary, rules: list[dict[str, Any]]) -> None:
    write_text(
        library.directory / RULES_FILE,
        "".join(json.dumps(rule, ensure_ascii=False) + "\n" for rule in rules),
    )


def standing_rule_ids(rules: list[dict[str, Any]]) -> set[str]:
    return {str(r.get("entry_id", "")).strip() for r in rules if str(r.get("entry_id", "")).strip()}


def build_standing_rules_block(rules: list[dict[str, Any]]) -> str:
    rows = [r for r in rules if str(r.get("text") or "").strip()]
    if not rows:
        return ""
    lines = [
        STANDING_RULES_HEADING,
        "These rules were promoted from repeatedly successful past skills. They "
        "apply to every attempt from here on; follow them unless the task "
        "explicitly conflicts.",
        "",
    ]
    for i, row in enumerate(rows, start=1):
        title = str(row.get("title") or "").strip()
        lines.append(f"[{i}] {title}" if title else f"[{i}]")
        lines.append(str(row.get("text") or "").strip())
        lines.append("")
    return "\n".join(lines).strip()


def build_standing_titles_block(rules: list[dict[str, Any]]) -> str:
    rows = [r for r in rules if str(r.get("text") or "").strip()]
    if not rows:
        return ""
    lines = ["## Already standing (do not propose a restatement of these)"]
    for row in rows:
        lines.append(f"- {str(row.get('title') or '').strip() or '(untitled)'}")
    return "\n".join(lines)


def last_decisions(library: SkillLibrary) -> list[dict[str, str]]:
    last: list[dict[str, str]] = []
    for row in read_jsonl(library.directory / PROMOTIONS_FILE):
        decisions = row.get("decisions")
        if isinstance(decisions, list) and decisions:
            last = [d for d in decisions if isinstance(d, dict)]
    return last


def build_last_decisions_block(decisions: list[dict[str, str]], *, label: str) -> str:
    if not decisions:
        return ""
    lines = [f"## Outcome of your last request ({label})"]
    for decision in decisions:
        entry_id = decision.get("entry_id", "?")
        if decision.get("promoted"):
            lines.append(f"- id={entry_id}  PROMOTED")
        else:
            lines.append(f"- id={entry_id}  REFUSED -- {decision.get('reason', 'unspecified')}")
    return "\n".join(lines)


def promotion_usage(library: SkillLibrary, candidates: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    skills = library.load_usage()["skills"]
    usage: dict[str, dict[str, int]] = {}
    for skill in candidates:
        entry_id = str(skill.get("entry_id", "")).strip()
        record = skills.get(entry_id) or {}
        usage[entry_id] = {
            "selections": int(record.get("promotion_selections") or 0),
            "offers": int(record.get("promotion_offers") or 0),
            "new_bests": int(record.get("new_bests") or 0),
        }
    return usage


def promote(
    library: SkillLibrary,
    nominees: list[str],
    *,
    candidates: list[dict[str, Any]],
    standing_rules: list[dict[str, Any]],
    usage: dict[str, dict[str, int]],
    veto: Callable[[dict[str, Any]], str | None] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    by_id = {str(s.get("entry_id", "")).strip(): s for s in candidates}
    already = standing_rule_ids(standing_rules)
    rules = list(standing_rules)
    promoted: list[dict[str, Any]] = []
    decisions: list[dict[str, str]] = []
    for entry_id in nominees:
        skill = by_id.get(entry_id)
        if skill is None or entry_id in already:
            decisions.append({"entry_id": entry_id, "reason": "not an active candidate"})
            continue
        new_bests = int((usage.get(entry_id) or {}).get("new_bests", 0))
        if new_bests < MIN_NEW_BESTS:
            decisions.append({
                "entry_id": entry_id,
                "reason": (
                    f"not yet in play on a round that improved the best result "
                    f"(new_bests={new_bests}, need {MIN_NEW_BESTS})"
                ),
            })
            continue
        message = veto(skill) if veto is not None else None
        if message:
            decisions.append({"entry_id": entry_id, "reason": f"integrity: {message}"})
            continue
        if not is_extractable(skill):
            decisions.append({
                "entry_id": entry_id,
                "reason": "no reusable rule bullet to stand on; it is a narrative of one attempt",
            })
            continue
        if len(rules) >= STANDING_RULE_LIMIT:
            decisions.append({
                "entry_id": entry_id,
                "reason": f"standing set is at its limit ({STANDING_RULE_LIMIT} rules)",
            })
            continue
        rule = {
            "entry_id": entry_id,
            "title": str(skill.get("title") or "").strip(),
            "text": str(skill.get("content") or "").strip(),
        }
        rules.append(rule)
        promoted.append(rule)
        already.add(entry_id)
        decisions.append({"entry_id": entry_id, "promoted": "yes"})
    if promoted:
        save_standing_rules(library, rules)
        for rule in promoted:
            library.update(rule["entry_id"], tier=STANDING_RULE_TIER)
    return promoted, decisions


def request_promotion(
    library: SkillLibrary,
    *,
    benchmark: Any,
    llm: Any,
    history: list[Attempt],
    iteration: int,
    task: str,
    iteration_context: str,
    best_eval_feedback: str,
    standing_rules: list[dict[str, Any]],
    context: str,
    compaction_block: str,
    context_budget: int,
    recorder: Any,
) -> bool:
    if iteration % PROMOTE_EVERY != 0:
        return False
    standing_ids = standing_rule_ids(standing_rules)
    candidates = [
        s for s in library.active()
        if str(s.get("entry_id", "")).strip() and str(s.get("entry_id", "")).strip() not in standing_ids
    ]
    if not candidates:
        return False
    usage = promotion_usage(library, candidates)
    catalog = build_skill_catalog(candidates, usage)
    compacted = context == "compaction" and bool(compaction_block.strip())
    system_prompt = benchmark.promoter_system_prompt()
    is_lower_better = benchmark.is_lower_better
    decisions_block = build_last_decisions_block(
        last_decisions(library), label=f"round {iteration - PROMOTE_EVERY}"
    )
    titles = build_standing_titles_block(standing_rules)
    ledger = build_skill_ledger(history)

    def assemble(attempt_history: str) -> str:
        return build_promoter_user_message(
            task=task,
            iteration_context=iteration_context,
            best_eval_feedback=best_eval_feedback,
            skill_catalog=catalog,
            context=context,
            compaction_block=compaction_block if compacted else "",
            standing_titles=titles,
            attempt_history=attempt_history,
            skill_ledger=ledger,
            last_decisions=decisions_block,
        )

    def messages_for(attempt_history: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": assemble(attempt_history)},
        ]

    def attempt_history_for(budget: int) -> str:
        if compacted or not history:
            return ""
        kept = select_recent_attempts(
            history, budget_tokens=budget, include_code=False,
            all_attempts=history, is_lower_better=is_lower_better,
        )
        return render_attempts_full(
            kept, include_code=False, all_attempts=history, is_lower_better=is_lower_better
        )

    attempt_history = attempt_history_for(budget_from_assembled(context_budget, assemble, (system_prompt,)))
    messages = messages_for(attempt_history)
    if attempt_history:
        attempt_history, messages = shrink_block_to_cap(
            context_budget, attempt_history, messages_for, attempt_history_for
        )
    try:
        raw, tokens, meta = llm.chat(
            messages,
            role="promoter",
            max_tokens=benchmark.settings.promoter_max_tokens,
            timeout=benchmark.settings.llm_timeout_sec,
        )
    except LLMUnavailableError:
        raise
    except Exception:
        return False
    counted = count_prompt_tokens(messages)
    cap = prompt_token_cap(context_budget)
    recorder.turn(
        iteration=iteration,
        phase="promoter",
        messages=messages,
        text=raw,
        meta={
            "completion_tokens_est": tokens,
            **(meta or {}),
            "prompt_tokens_counted": counted,
            "prompt_token_cap": cap,
            "over_cap": counted > cap,
        },
    )
    nominees, rationale = parse_promoter_response(raw, [str(s.get("entry_id", "")).strip() for s in candidates])
    promoted, decisions = promote(
        library,
        nominees,
        candidates=candidates,
        standing_rules=standing_rules,
        usage=usage,
        veto=benchmark.promotion_veto,
    )
    append_jsonl(
        library.directory / PROMOTIONS_FILE,
        {
            "timestamp_utc": utc_now(),
            "iteration": iteration,
            "nominees": list(nominees),
            "rationale": rationale,
            "decisions": decisions,
            "promoted_count": sum(1 for d in decisions if d.get("promoted")),
            "refused_count": sum(1 for d in decisions if not d.get("promoted")),
            "candidate_count": len(candidates),
            "standing_rules_after": len(standing_rules) + len(promoted),
        },
    )
    return bool(promoted)
