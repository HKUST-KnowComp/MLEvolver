import hashlib
import json
import re
from pathlib import Path
from typing import Any

from mlevolver.history import Attempt, format_attempt_full, format_execution_metrics_summary, render_attempts_full
from mlevolver.prompts import COMPACTION_SYSTEM_PROMPT, build_compaction_user_message
from mlevolver.recorder import append_jsonl, write_json, write_text
from mlevolver.tokens import count_prompt_tokens, count_tokens

TAIL_TOKENS = 4096
HOT_ATTEMPTS = 3
TOOL_OUTPUT_MAX_CHARS = 2000
FIT_FIELD_CAPS = (2000, 1000, 500, 250)
FIT_TEXT_CAPS = (32000, 16000, 8000, 4000, 2000, 1000, 400)
FIT_STUB_MAX_CHARS = 400
FIT_SUMMARY_CAPS = (16000, 8000, 4000, 2000)

SUMMARY_FILE = "compaction_summary.md"
TAIL_FILE = "compaction_tail.md"
TAIL_ATTEMPTS_FILE = "compaction_tail_attempts.json"
STATE_FILE = "compaction_state.json"
EVENTS_FILE = "compaction_events.jsonl"
SKIPS_FILE = "compaction_skips.jsonl"

NORMAL_SKIP_REASONS = frozenset({"nothing_to_compact"})

_COMPACT_ATTEMPT_KEYS = ("attempt_id", "iteration", "action", "metrics", "code", "terminal", "action_rationale")
_STATE_KEY = {"previous_tail": "tail", "head": "head", "previous_summary": "summary"}
_ANALYSIS_TAG = re.compile(r"<analysis\b[^>]*>.*?</analysis>", re.IGNORECASE | re.DOTALL)
_LEADING_SCRATCH_HEADING = re.compile(r"^\s*##\s+(?:Analysis|Scratchpad)\s*\n", re.IGNORECASE)


def truncate_tool_output(value: str, *, max_chars: int = TOOL_OUTPUT_MAX_CHARS) -> str:
    text = value or ""
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n[truncated]"


def cap_line_head_tail(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head_len = max_chars // 2
    tail_len = max_chars - head_len
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]} [... {omitted} chars omitted ...] {text[len(text) - tail_len:]}"


def cap_text_head_tail(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head_len = max_chars // 2
    tail_len = max_chars - head_len
    omitted = len(text) - head_len - tail_len
    return (
        f"{text[:head_len]}\n[... {omitted} chars omitted to fit the summary prompt ...]\n"
        f"{text[len(text) - tail_len:]}"
    )


def format_attempt_stub(attempt: Attempt, *, max_chars: int = FIT_STUB_MAX_CHARS) -> str:
    parts = [f"{attempt.get('attempt_id') or 'round'}: action={attempt.get('action') or '(unknown)'}"]
    metrics_summary = format_execution_metrics_summary(attempt.get("metrics"))
    if metrics_summary:
        parts.append(metrics_summary.removeprefix("[metrics] ").strip())
    parts.append("detail omitted (see records)")
    return cap_line_head_tail("; ".join(parts), max_chars)


def serialize_attempt(attempt: Attempt, *, max_chars: int = TOOL_OUTPUT_MAX_CHARS) -> str:
    header = (
        f"[Round {attempt.get('attempt_id') or 'round'}] attempt={attempt.get('iteration')}; "
        f"action={attempt.get('action') or '(unknown)'}"
    )
    metrics_summary = format_execution_metrics_summary(attempt.get("metrics"))
    if metrics_summary:
        header = f"{header}; {metrics_summary.removeprefix('[metrics] ').strip()}"
    chunks = [cap_line_head_tail(header, max_chars)]
    code = (attempt.get("code") or "").strip()
    if code:
        chunks.append(f"[Code]:\n{truncate_tool_output(code, max_chars=max_chars)}")
    terminal = attempt.get("terminal") or []
    if isinstance(terminal, list):
        terminal_text = "\n".join(str(line) for line in terminal if str(line).strip())
    else:
        terminal_text = str(terminal)
    terminal_text = terminal_text.strip()
    if terminal_text:
        chunks.append(f"[Terminal]:\n{truncate_tool_output(terminal_text, max_chars=max_chars)}")
    rationale = (attempt.get("action_rationale") or "").strip()
    if rationale:
        chunks.append(f"[Action rationale]:\n{truncate_tool_output(rationale, max_chars=max_chars)}")
    return "\n".join(chunks)


def select_split_index(texts: list[str], *, tail_tokens: int) -> int:
    if not texts:
        return 0
    budget = max(0, int(tail_tokens))
    total = 0
    split = len(texts)
    for index in range(len(texts) - 1, -1, -1):
        next_total = total + count_tokens(texts[index])
        if next_total > budget:
            if split == len(texts):
                split = index
            break
        total = next_total
        split = index
    return split


def attempts_after(history: list[Attempt], boundary: int | None) -> list[Attempt]:
    if boundary is None or boundary <= 0:
        return list(history)
    return [a for a in history if (a.get("iteration") or 0) > boundary]


def should_compact(
    *,
    prev_total_tokens: int | None,
    limit: int,
    attempts_since: int,
    min_attempts: int,
) -> tuple[bool, str]:
    if attempts_since < min_attempts:
        return False, ""
    if prev_total_tokens is not None and prev_total_tokens >= limit:
        return True, "tokens"
    return False, ""


def _load_text(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _save_text(path: Path, text: str) -> None:
    write_text(path, (text or "").strip() + "\n")


def _tail_sha(text: str) -> str:
    return hashlib.sha256((text or "").strip().encode("utf-8", "surrogatepass")).hexdigest()


def _save_tail_attempts(path: Path, attempts: list[Attempt], tail_text: str) -> None:
    payload = {
        "tail_sha256": _tail_sha(tail_text),
        "attempts": [{k: a.get(k) for k in _COMPACT_ATTEMPT_KEYS if k in a} for a in attempts],
    }
    write_text(path, json.dumps(payload, default=str) + "\n")


def _load_tail_attempts(path: Path, tail_text: str) -> list[Attempt] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("tail_sha256") != _tail_sha(tail_text):
        return None
    attempts = data.get("attempts")
    if not isinstance(attempts, list) or not all(isinstance(a, dict) for a in attempts):
        return None
    return attempts


def _load_state(path: Path) -> dict[str, int]:
    state = {"last_compacted_iteration": 0, "compaction_count": 0}
    if not path.is_file():
        return state
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return state
    if not isinstance(data, dict):
        return state
    state["last_compacted_iteration"] = int(data.get("last_compacted_iteration") or 0)
    state["compaction_count"] = int(data.get("compaction_count") or 0)
    rejections = int(data.get("consecutive_rejections") or 0)
    if rejections > 0:
        state["consecutive_rejections"] = rejections
    return state


def _save_state(path: Path, state: dict[str, int]) -> None:
    payload = {
        "last_compacted_iteration": int(state.get("last_compacted_iteration") or 0),
        "compaction_count": int(state.get("compaction_count") or 0),
    }
    rejections = int(state.get("consecutive_rejections") or 0)
    if rejections > 0:
        payload["consecutive_rejections"] = rejections
    write_json(path, payload)


def _render_compact(attempts: list[Attempt], field_cap: int | None) -> str:
    if field_cap is None:
        return "\n".join(format_attempt_stub(a) for a in attempts).strip()
    return "\n\n".join(serialize_attempt(a, max_chars=field_cap) for a in attempts).strip()


def _summary_messages(previous_summary: str, head: str, previous_tail: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_compaction_user_message(
                previous_summary=previous_summary,
                attempts_since=head,
                previous_tail=previous_tail,
            ),
        },
    ]


def fit_summary_messages(
    *,
    previous_summary: str,
    previous_tail: str,
    previous_tail_attempts: list[Attempt] | None,
    head_attempts: list[Attempt],
    fit_limit: int,
) -> dict[str, Any]:
    state = {
        "summary": (previous_summary or "").strip(),
        "tail": (previous_tail or "").strip(),
        "head": _render_compact(head_attempts, FIT_FIELD_CAPS[0]) if head_attempts else "",
    }
    trims: dict[str, str] = {}

    def build() -> tuple[list[dict[str, str]], int]:
        msgs = _summary_messages(state["summary"], state["head"], state["tail"])
        return msgs, count_prompt_tokens(msgs)

    messages, tokens = build()
    untrimmed = tokens

    def done(fits: bool) -> dict[str, Any]:
        return {
            "messages": messages,
            "prompt_tokens": tokens,
            "untrimmed_tokens": untrimmed,
            "trims": [f"{k}:{v}" for k, v in trims.items()],
            "fits": fits,
        }

    if tokens <= fit_limit:
        return done(True)

    def candidates():
        if state["tail"]:
            if previous_tail_attempts:
                for cap in FIT_FIELD_CAPS:
                    yield "previous_tail", f"fields@{cap}", _render_compact(previous_tail_attempts, cap)
                yield "previous_tail", "stubs", _render_compact(previous_tail_attempts, None)
                for cap in FIT_TEXT_CAPS:
                    yield "previous_tail", f"stubs_chars@{cap}", cap_text_head_tail(state["tail"], cap)
            else:
                text = state["tail"]
                for cap in FIT_TEXT_CAPS:
                    yield "previous_tail", f"chars@{cap}", cap_text_head_tail(text, cap)
        if head_attempts:
            for cap in FIT_FIELD_CAPS[1:]:
                yield "head", f"fields@{cap}", _render_compact(head_attempts, cap)
            yield "head", "stubs", _render_compact(head_attempts, None)
            n = len(head_attempts)
            keep = n // 2
            while True:
                dropped = head_attempts[: n - keep]
                note = (
                    f"[{len(dropped)} older rounds omitted to fit the summary prompt: "
                    f"attempts {dropped[0].get('iteration')}-{dropped[-1].get('iteration')}]"
                )
                kept = _render_compact(head_attempts[n - keep:], None) if keep else ""
                yield "head", f"omitted_oldest={len(dropped)}", "\n".join(p for p in (note, kept) if p)
                if keep == 0:
                    break
                keep //= 2
        if state["summary"]:
            text = state["summary"]
            for cap in FIT_SUMMARY_CAPS:
                yield "previous_summary", f"chars@{cap}", cap_text_head_tail(text, cap)

    for component, label, text in candidates():
        text = text.strip()
        if len(text) >= len(state[_STATE_KEY[component]]):
            continue
        state[_STATE_KEY[component]] = text
        trims[component] = label
        messages, tokens = build()
        if tokens <= fit_limit:
            return done(True)
    return done(False)


def abnormal_skip_reason(result: dict[str, Any] | None) -> str:
    reason = str((result or {}).get("skip_reason") or "")
    return "" if reason in NORMAL_SKIP_REASONS else reason


def summary_reply_rejection(summary: str, meta: dict[str, Any] | None) -> str:
    field = (meta or {}).get("assistant_content_field")
    if field is not None and field != "content":
        if field in ("reasoning_content", "reasoning"):
            return "summary_reasoning_only"
        return "summary_empty"
    if not (summary or "").strip():
        return "summary_empty"
    return ""


def summary_reply_truncated(completion_tokens: Any, meta: dict[str, Any] | None, max_tokens: int) -> bool:
    meta = meta or {}
    if meta.get("incomplete_reason") or meta.get("finish_reason") == "length":
        return True
    tokens = completion_tokens if isinstance(completion_tokens, int) else meta.get("completion_tokens_est")
    return isinstance(tokens, int) and tokens >= int(max_tokens)


def strip_scratchpad(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    text = _ANALYSIS_TAG.sub("", text).strip()
    heading = _LEADING_SCRATCH_HEADING.match(text)
    if heading:
        rest = text[heading.end():]
        next_heading = re.search(r"^[ \t]*#{2,6}[ \t]+", rest, re.MULTILINE)
        text = rest[next_heading.start():].strip() if next_heading else ""
    objective = re.search(r"^\s*##\s+Objective\b", text, re.IGNORECASE | re.MULTILINE)
    if objective:
        return text[objective.start():].strip()
    summary = re.search(r"^\s*##\s+Summary\s*\n(.*)\Z", text, re.IGNORECASE | re.DOTALL)
    if summary:
        return summary.group(1).strip()
    return text


def build_compaction_block(
    *,
    task: str,
    summary: str,
    history: list[Attempt],
    last_compacted_iteration: int,
    just_compacted: bool,
    tail: str,
    reasoning_cap: int | None,
) -> str:
    summary_text = (summary or "").strip()
    tail_text = (tail or "").strip()
    newer = attempts_after(history, last_compacted_iteration if last_compacted_iteration > 0 else None)
    parts = [f"## Original goal\n{(task or '').strip() or '(empty task)'}"]
    if summary_text:
        parts.append("## Compaction summary")
        if just_compacted:
            parts.append("This session continues from a compressed history.")
        parts.append(summary_text)
        parts.append("## Retained recent context")
        parts.append(tail_text or "(none)")
        if newer:
            parts.append("## L0 attempts after compaction")
            parts.append(render_attempts_full(newer, reasoning_cap_tokens=reasoning_cap))
    else:
        parts.append("## Compaction summary")
        parts.append("(none yet)")
        rendered = render_attempts_full(history, reasoning_cap_tokens=reasoning_cap) if history else "(no prior attempt yet)"
        parts.extend(["## L0 history", rendered])
    return "\n\n".join(parts)


def run_compaction(
    *,
    history: list[Attempt],
    directory: Path,
    iteration: int,
    prev_total_tokens: int | None,
    context_budget: int,
    llm: Any,
    reasoning_cap: int | None,
    recorder: Any,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    directory = Path(directory)
    summary_path = directory / SUMMARY_FILE
    tail_path = directory / TAIL_FILE
    tail_attempts_path = directory / TAIL_ATTEMPTS_FILE
    state_path = directory / STATE_FILE
    prior_summary = _load_text(summary_path)
    prior_tail = _load_text(tail_path)
    prior_state = _load_state(state_path)
    last = prior_state["last_compacted_iteration"]
    active = attempts_after(history, last if last > 0 else None)
    attempts_since = len(active) + (1 if prior_tail.strip() else 0)
    limit = max(0, int(context_budget))
    min_attempts = 2 if prior_summary else max(2, HOT_ATTEMPTS)
    triggered, reason = should_compact(
        prev_total_tokens=prev_total_tokens,
        limit=limit,
        attempts_since=max(len(active), attempts_since),
        min_attempts=min_attempts,
    )
    result: dict[str, Any] = {
        "compacted": False,
        "reason": reason,
        "summary": prior_summary,
        "tail": prior_tail,
        "state": prior_state,
        "just_compacted": False,
        "skip_reason": "",
        "consecutive_rejections": int(prior_state.get("consecutive_rejections") or 0),
    }
    if not triggered:
        return result
    if not active and not prior_tail.strip():
        result["skip_reason"] = "nothing_to_compact"
        return result

    full_texts = [format_attempt_full(a, reasoning_cap_tokens=reasoning_cap) for a in active]
    split = select_split_index(full_texts, tail_tokens=TAIL_TOKENS)
    head_attempts, tail_attempts = active[:split], active[split:]
    head = "\n\n".join(serialize_attempt(a) for a in head_attempts).strip()
    tail = render_attempts_full(tail_attempts, reasoning_cap_tokens=reasoning_cap) if tail_attempts else ""
    summary_input = "\n\n".join(part for part in (prior_tail.strip(), head) if part).strip()
    if (not head.strip() and not prior_summary.strip()) or not summary_input:
        result["skip_reason"] = "nothing_to_compact"
        return result

    summary_output = int(max_tokens)
    fit_limit = max(0, int(context_budget) - summary_output)

    def skip(skip_reason: str, **extra: Any) -> dict[str, Any]:
        result["skip_reason"] = skip_reason
        row: dict[str, Any] = {
            "iteration": iteration,
            "reason": reason,
            "skip_reason": skip_reason,
            "prev_total_tokens": prev_total_tokens,
            "summary_fit_limit": fit_limit,
            "summary_output_tokens": summary_output,
        }
        row.update(extra)
        append_jsonl(directory / SKIPS_FILE, row)
        return result

    fit = fit_summary_messages(
        previous_summary=prior_summary,
        previous_tail=prior_tail,
        previous_tail_attempts=_load_tail_attempts(tail_attempts_path, prior_tail),
        head_attempts=list(head_attempts),
        fit_limit=fit_limit,
    )
    messages = fit["messages"]
    summary_prompt_tokens = int(fit["prompt_tokens"])
    trims = list(fit["trims"])
    if not fit["fits"]:
        return skip(
            "summary_prompt_unfittable",
            summary_prompt_tokens=summary_prompt_tokens,
            summary_prompt_tokens_untrimmed=int(fit["untrimmed_tokens"]),
            summary_input_trims=trims,
        )
    try:
        raw, completion_tokens, meta = llm.chat(messages, role="compaction", max_tokens=summary_output, timeout=timeout)
        summary = strip_scratchpad(raw or "")
    except Exception as exc:
        return skip(
            "summary_call_failed",
            summary_prompt_tokens=summary_prompt_tokens,
            summary_input_trims=trims,
            error=f"{type(exc).__name__}: {exc}"[:500],
        )
    recorder.turn(
        iteration=iteration,
        phase="compaction",
        messages=list(messages),
        text=raw,
        meta={"completion_tokens_est": completion_tokens, **(meta or {})},
    )
    truncated = summary_reply_truncated(completion_tokens, meta, summary_output)
    rejection = summary_reply_rejection(summary, meta)
    if rejection:
        rejections = int(prior_state.get("consecutive_rejections") or 0) + 1
        rejected_state = {**prior_state, "consecutive_rejections": rejections}
        _save_state(state_path, rejected_state)
        result["state"] = rejected_state
        result["consecutive_rejections"] = rejections
        return skip(
            rejection,
            summary_prompt_tokens=summary_prompt_tokens,
            summary_input_trims=trims,
            summary_completion_tokens=completion_tokens,
            summary_truncated=truncated,
            assistant_content_field=(meta or {}).get("assistant_content_field"),
            consecutive_rejections=rejections,
        )

    boundary_attempts = active if active else history
    state = {
        "last_compacted_iteration": max((a.get("iteration") or 0) for a in boundary_attempts)
        if boundary_attempts
        else last,
        "compaction_count": prior_state["compaction_count"] + 1,
    }
    _save_text(summary_path, summary)
    _save_text(tail_path, tail)
    _save_tail_attempts(tail_attempts_path, list(tail_attempts), tail)
    _save_state(state_path, state)
    event: dict[str, Any] = {
        "iteration": iteration,
        "reason": reason,
        "prev_total_tokens": prev_total_tokens,
        "tail_budget_tokens": TAIL_TOKENS,
        "token_limit": limit,
        "head_tokens": count_tokens(head),
        "tail_tokens": count_tokens(tail),
        "summary_prompt_tokens": summary_prompt_tokens,
        "summary_fit_limit": fit_limit,
        "summary_output_tokens": summary_output,
        "summary_completion_tokens": completion_tokens,
        "summary_truncated": truncated,
        "summary_input_trimmed": bool(trims),
    }
    if reasoning_cap is not None:
        event["reasoning_cap_tokens"] = int(reasoning_cap)
    if trims:
        event["summary_input_trims"] = trims
        event["summary_prompt_tokens_untrimmed"] = int(fit["untrimmed_tokens"])
    append_jsonl(directory / EVENTS_FILE, event)
    return {
        "compacted": True,
        "reason": reason,
        "summary": summary,
        "tail": tail,
        "state": state,
        "just_compacted": True,
        "skip_reason": "",
        "consecutive_rejections": 0,
        "summary_truncated": truncated,
        "summary_input_trims": trims,
    }
