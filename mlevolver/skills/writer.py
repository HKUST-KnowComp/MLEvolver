import json
from collections.abc import Callable
from typing import Any

from mlevolver.history import (
    Attempt,
    agent_visible_metrics,
    drop_redundant_terminal_lines,
    format_metric_value,
    label_attempt_progress,
    one_line_outcome,
    skills_marker,
)
from mlevolver.llm import LLMUnavailableError
from mlevolver.prompts import build_skill_writer_user_message
from mlevolver.skills.library import SkillLibrary
from mlevolver.skills.merging import merge_on_write
from mlevolver.tokens import count_prompt_tokens, prompt_token_cap

REASONING_MAX_CHARS = 8_000
TERMINAL_MAX_CHARS = 4_000
PREVIOUS_CODE_CAPS: tuple[int, ...] = (16_000, 8_000, 4_000, 2_000)
TIGHTER_CAPS: tuple[tuple[int, int], ...] = ((4_000, 2_000), (2_000, 1_000), (1_000, 500))
EMPTY_REPLY_SKILL = "- No summary returned."
ERROR_MAX_CHARS = 300


def _is_seed(attempt: Any) -> bool:
    if not isinstance(attempt, dict):
        return False
    try:
        return int(attempt.get("iteration")) == 0
    except (TypeError, ValueError):
        return False


def skill_writer_window(history: list[Attempt], *, last_written: int) -> tuple[list[Attempt], int]:
    n = len(history)
    if n == 0 or n <= last_written:
        return [], last_written
    floor = 1 if _is_seed(history[0]) else 0
    start = max(floor, min(int(last_written), n - 2))
    return history[start:n], n


def unwritten_attempts(history: list[Attempt], *, last_written: int) -> list[Attempt]:
    if len(history) <= last_written:
        return []
    return history[last_written:]


def _is_extract_failure_terminal(content: str) -> bool:
    head = content[:1200]
    return "Could not extract Python fence:" in head or "extract_error=" in head


def skill_writer_gate(attempts: list[Attempt]) -> bool:
    executed = [
        content
        for attempt in attempts
        for content in (attempt.get("terminal") or [])
        if not _is_extract_failure_terminal(content)
    ]
    if not executed:
        return False
    return not all("syntaxerror" in t.lower() or "indentationerror" in t.lower() for t in executed)


def head_tail(text: str | None, max_chars: int | None) -> str:
    text = (text or "").strip()
    if max_chars is None or len(text) <= int(max_chars):
        return text
    keep = max(0, int(max_chars))
    head = (keep + 1) // 2
    tail = keep - head
    omitted = len(text) - keep
    tail_text = text[len(text) - tail:] if tail else ""
    return f"{text[:head]}\n... [{omitted} chars omitted] ...\n{tail_text}"


def _outcome(attempt: Attempt) -> str:
    score = (attempt.get("metrics") or {}).get("mlebench_score")
    if score is not None:
        return f"scored, mlebench_score={format_metric_value('mlebench_score', score)}"
    return one_line_outcome(attempt)


def _prior_attempts(attempt: Attempt, all_attempts: list[Attempt] | None) -> list[Attempt]:
    attempts = list(all_attempts or [])
    for i, other in enumerate(attempts):
        if other is attempt:
            return attempts[:i]
    attempt_id = attempt.get("attempt_id")
    for i, other in enumerate(attempts):
        if attempt_id is not None and other.get("attempt_id") == attempt_id:
            return attempts[:i]
    return attempts


def summary_line(attempt: Attempt, *, all_attempts: list[Attempt] | None, is_lower_better: bool) -> str:
    attempt_id = attempt.get("attempt_id") or "round"
    action = attempt.get("action") or "(unknown)"
    progress = label_attempt_progress(
        attempt, _prior_attempts(attempt, all_attempts), is_lower_better=is_lower_better
    )
    return f"{attempt_id}: action={action}; outcome={_outcome(attempt)}; progress={progress}{skills_marker(attempt)}"


def _terminal_text(attempt: Attempt) -> str:
    return drop_redundant_terminal_lines("\n\n".join(attempt.get("terminal") or []))


def format_attempt_for_skill_writer(
    attempt: Attempt,
    *,
    all_attempts: list[Attempt] | None,
    is_lower_better: bool,
    reasoning_max: int = REASONING_MAX_CHARS,
    terminal_max: int = TERMINAL_MAX_CHARS,
    code_max: int | None = None,
) -> str:
    rationale = attempt.get("action_rationale")
    reasoning = head_tail(attempt.get("reasoning"), reasoning_max)
    code = head_tail(attempt.get("code"), code_max)
    terminal = head_tail(_terminal_text(attempt), terminal_max)
    return "\n".join(
        [
            f"=== {attempt.get('attempt_id', 'round')} | attempt={attempt.get('iteration')} "
            f"| action={attempt.get('action')} ===",
            f"metrics: {json.dumps(agent_visible_metrics(attempt.get('metrics') or {}), ensure_ascii=False)}",
            f"action_selector_rationale: {rationale or '(none)'}",
            "round_summary: "
            + summary_line(attempt, all_attempts=all_attempts, is_lower_better=is_lower_better),
            "coder_reasoning:",
            reasoning or "(none)",
            "code:",
            code or "(no code)",
            "terminal:",
            terminal or "(none beyond the metrics above)",
        ]
    )


def format_attempts_for_skill_writer(
    attempts: list[Attempt],
    *,
    all_attempts: list[Attempt] | None,
    is_lower_better: bool,
    reasoning_max: int = REASONING_MAX_CHARS,
    terminal_max: int = TERMINAL_MAX_CHARS,
    code_max_by_index: dict[int, int] | None = None,
) -> str:
    if not attempts:
        return "(no L0 rounds yet)"
    caps = code_max_by_index or {}
    return "\n\n".join(
        format_attempt_for_skill_writer(
            attempt,
            all_attempts=all_attempts if all_attempts is not None else attempts,
            is_lower_better=is_lower_better,
            reasoning_max=reasoning_max,
            terminal_max=terminal_max,
            code_max=caps.get(i),
        )
        for i, attempt in enumerate(attempts)
    )


def fit_skill_writer_log(
    attempts: list[Attempt],
    *,
    all_attempts: list[Attempt] | None,
    is_lower_better: bool,
    system_prompt: str,
    focus_suffixes: list[str],
    context_budget: int,
) -> tuple[str, dict[str, Any]]:
    attempts = list(attempts)
    worst_suffix = max([s for s in focus_suffixes if s] or [""], key=len)
    cap = prompt_token_cap(context_budget)

    def render(kept: list[Attempt], previous_code: int | None, rmax: int, tmax: int) -> str:
        caps = {len(kept) - 2: previous_code} if previous_code is not None and len(kept) >= 2 else None
        return format_attempts_for_skill_writer(
            kept,
            all_attempts=all_attempts,
            is_lower_better=is_lower_better,
            reasoning_max=rmax,
            terminal_max=tmax,
            code_max_by_index=caps,
        )

    def count(text: str) -> int:
        return count_prompt_tokens(
            [
                {"role": "system", "content": system_prompt or ""},
                {"role": "user", "content": build_skill_writer_user_message(f"{text}{worst_suffix}")},
            ]
        )

    kept = attempts
    previous_code: int | None = None
    rmax, tmax = REASONING_MAX_CHARS, TERMINAL_MAX_CHARS
    trims: list[str] = []
    text = render(kept, previous_code, rmax, tmax)
    counted = count(text)
    if cap > 0:
        while counted > cap and len(kept) > 2:
            trims.append(f"drop:{kept[0].get('attempt_id')}")
            kept = kept[1:]
            text = render(kept, previous_code, rmax, tmax)
            counted = count(text)
        if len(kept) >= 2:
            previous_len = len((kept[-2].get("code") or "").strip())
            for code_cap in PREVIOUS_CODE_CAPS:
                if counted <= cap:
                    break
                if previous_len <= code_cap:
                    continue
                previous_code = code_cap
                trims.append(f"previous_code:{code_cap}")
                text = render(kept, previous_code, rmax, tmax)
                counted = count(text)
        longest_reasoning = max((len((a.get("reasoning") or "").strip()) for a in kept), default=0)
        longest_terminal = max((len(_terminal_text(a).strip()) for a in kept), default=0)
        for r, t in TIGHTER_CAPS:
            if counted <= cap:
                break
            if longest_reasoning <= r and longest_terminal <= t:
                continue
            rmax, tmax = r, t
            trims.append(f"caps:{r}/{t}")
            text = render(kept, previous_code, rmax, tmax)
            counted = count(text)
    record = {
        "skill_writer_attempts": [str(a.get("attempt_id")) for a in kept],
        "skill_writer_attempts_dropped": len(attempts) - len(kept),
        "skill_writer_trims": trims,
        "prompt_tokens_counted": int(counted),
        "prompt_token_cap": int(cap),
        "over_cap": bool(cap > 0 and counted > cap),
    }
    return text, record


def write_skills(
    library: SkillLibrary,
    history: list[Attempt],
    *,
    last_written: int,
    topics: list[str],
    llm: Any,
    system_prompt: str,
    max_tokens: int,
    gate: Callable[[list[Attempt]], bool] | None,
    is_lower_better: bool,
    context_budget: int,
    recorder: Any,
    iteration: int,
    timeout: float,
) -> int:
    focus = [t.strip() for t in topics if t.strip()]
    if not focus:
        return last_written
    attempts, end = skill_writer_window(history, last_written=last_written)
    if not attempts:
        return last_written
    if gate is not None and not gate(unwritten_attempts(history, last_written=last_written)):
        return end
    log, record = fit_skill_writer_log(
        attempts,
        all_attempts=history,
        is_lower_better=is_lower_better,
        system_prompt=system_prompt,
        focus_suffixes=[f"\n\nFocus this entry on: {t}" for t in focus],
        context_budget=context_budget,
    )
    failed = 0
    for topic in focus:
        user = f"{log}\n\nFocus this entry on: {topic}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_skill_writer_user_message(user)},
        ]
        try:
            raw, tokens, meta = llm.chat(messages, role="skill_writer", max_tokens=max_tokens, timeout=timeout)
        except LLMUnavailableError:
            raise
        except Exception as exc:
            failed += 1
            message = " ".join(str(exc).split())
            if len(message) > ERROR_MAX_CHARS:
                message = message[:ERROR_MAX_CHARS] + "..."
            error = f"{type(exc).__name__}: {message}"
            print(
                f"[skill_writer] call failed, nothing written (topic={topic!r}, "
                f"checkpoint stays {last_written}): {error}",
                flush=True,
            )
            recorder.turn(
                iteration=iteration,
                phase="skill_writer",
                messages=messages,
                text="",
                meta={**record, "skill_writer_error": error, "skill_topic": topic, "written": False},
            )
            continue
        content = (raw or "").strip() or EMPTY_REPLY_SKILL
        recorder.turn(
            iteration=iteration,
            phase="skill_writer",
            messages=messages,
            text=content,
            meta={"completion_tokens_est": tokens, **(meta or {}), **record, "skill_topic": topic},
        )
        skill = library.append(content)
        if library.merging:
            merge_on_write(library, skill)
    return last_written if failed else end
