import re
from typing import Any, TypedDict

from mlevolver.tokens import cap_reasoning


class Attempt(TypedDict, total=False):
    attempt_id: str
    iteration: int
    action: str
    action_rationale: str | None
    reasoning: str | None
    code: str | None
    terminal: list[str]
    metrics: dict[str, Any]
    digest: str | None
    skills_used: list[str]
    unfold_count: int


AGENT_HIDDEN_METRIC_KEYS: frozenset[str] = frozenset({"static_check_warnings"})


def agent_visible_metrics(metrics: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (metrics or {}).items() if k not in AGENT_HIDDEN_METRIC_KEYS}


MODEL_CALL_FAILURE_ERROR_PREFIXES: tuple[str, ...] = ("coder_call_error:", "endpoint_outage:")
MODEL_CALL_FAILURE_NOTE = (
    "no code was generated this round (infrastructure issue, not a kernel failure)"
)


def is_model_call_failure_error(error: Any) -> bool:
    return isinstance(error, str) and error.startswith(MODEL_CALL_FAILURE_ERROR_PREFIXES)


def is_model_call_failure_attempt(attempt: Any) -> bool:
    if not isinstance(attempt, dict) or attempt.get("code"):
        return False
    metrics = attempt.get("metrics")
    return isinstance(metrics, dict) and is_model_call_failure_error(metrics.get("error"))


def model_call_failure_neutral_error(error: str) -> str:
    marker = next(p for p in MODEL_CALL_FAILURE_ERROR_PREFIXES if error.startswith(p))
    return f"{marker} {MODEL_CALL_FAILURE_NOTE}"


def neutralize_model_call_failure_attempt(attempt: Any) -> None:
    if not is_model_call_failure_attempt(attempt):
        return
    neutral = model_call_failure_neutral_error(attempt["metrics"]["error"])
    attempt["terminal"] = [neutral]
    attempt["metrics"] = {**attempt["metrics"], "error": neutral}


def finalize_attempt(
    history: list[Attempt],
    *,
    iteration: int,
    action: str,
    action_rationale: str | None = None,
    reasoning: str | None = None,
    code: str | None = None,
    terminal: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    skills_used: list[str] | None = None,
    attempt_id: str | None = None,
) -> Attempt:
    if attempt_id is None:
        attempt_id = f"round_{len(history) + 1}"
    attempt: Attempt = {
        "attempt_id": attempt_id,
        "iteration": iteration,
        "action": action,
        "action_rationale": action_rationale,
        "reasoning": reasoning,
        "code": code,
        "terminal": list(terminal or []),
        "metrics": dict(metrics or {}),
        "digest": None,
    }
    if skills_used is not None:
        attempt["skills_used"] = [str(x).strip() for x in skills_used if str(x).strip()]
    neutralize_model_call_failure_attempt(attempt)
    history.append(attempt)
    return attempt


def set_digest(attempt: Attempt, digest: str) -> None:
    attempt["digest"] = digest.strip() or None


def _truncate(text: str, max_len: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}\n... [truncated]"


DIGEST_MAX_CHARS = 800
OUTCOME_FALLBACK_MAX_CHARS = 300
OUTCOMES_TERMINAL_MAX_CHARS = 1600
OUTCOMES_REASONING_MAX_CHARS = 4000

METRIC_DISPLAY_ORDER: tuple[str, ...] = (
    "compiled",
    "correct",
    "speedup",
    "runtime",
    "ref_runtime",
    "mlebench_score",
    "leaderboard_tier",
    "leaderboard_rank",
    "submission_validation_ok",
    "error",
)


def format_metric_value(key: str, value: Any) -> str:
    if key == "speedup":
        try:
            return f"{float(value):.4f}x"
        except (TypeError, ValueError):
            return str(value)
    if key in ("runtime", "ref_runtime", "mlebench_score"):
        try:
            return f"{float(value):.6g}"
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def format_execution_metrics_summary(metrics: dict | None) -> str:
    if not metrics:
        return ""
    parts: list[str] = []
    for key in METRIC_DISPLAY_ORDER:
        if key not in metrics:
            continue
        value = metrics.get(key)
        if value is None:
            continue
        if key == "error" and not str(value).strip():
            continue
        parts.append(f"{key}={format_metric_value(key, value)}")
    if not parts:
        return ""
    return "[metrics] " + "; ".join(parts)


def one_line_outcome(attempt: Attempt) -> str:
    metrics = attempt.get("metrics") or {}
    if metrics.get("correct") is True:
        speedup = metrics.get("speedup")
        return f"correct, speedup={speedup if speedup is not None else 'n/a'}"
    if metrics.get("compiled") is False or metrics.get("error"):
        err = str(metrics.get("error") or "")
        if "extract" in err.lower() or "coder_call" in err.lower():
            return "failed (generation/extract)"
        return "incorrect or compile/runtime failure"
    terminal_items = attempt.get("terminal") or []
    terminal_blob = "\n".join(terminal_items) or "(no terminal output)"
    if "kernel_bench_correct: true" in terminal_blob.lower():
        speedup = ""
        for line in terminal_items:
            if "KERNEL_BENCH_SPEEDUP:" in line:
                speedup = line.split(":", 1)[1].strip()
                break
        return f"correct, speedup={speedup or 'n/a'}"
    if "extract_error" in terminal_blob.lower() or "coder_call_error" in terminal_blob.lower():
        return "failed (generation/extract)"
    return _truncate(drop_redundant_terminal_lines(terminal_blob) or terminal_blob,
                     OUTCOME_FALLBACK_MAX_CHARS)


def format_skills_in_play(attempt: Attempt) -> str | None:
    if "skills_used" not in attempt:
        return None
    ids = [str(x).strip() for x in (attempt.get("skills_used") or []) if str(x).strip()]
    return ", ".join(ids) if ids else "(none)"


def skills_marker(attempt: Attempt) -> str:
    rendered = format_skills_in_play(attempt)
    if rendered is None or rendered == "(none)":
        return ""
    return f" [skills: {rendered.replace(', ', ',')}]"


def build_skill_ledger(history: list[Attempt]) -> str:
    cells: list[str] = []
    for attempt in history:
        attempt_id = str(attempt.get("attempt_id") or "r")
        num = attempt_id.split("_")[-1] if "_" in attempt_id else attempt_id
        rendered = format_skills_in_play(attempt)
        if rendered is None:
            continue
        cells.append(f"r{num}:{'-' if rendered == '(none)' else rendered.replace(', ', ',')}")
    return " ".join(cells)


def format_digest_fallback(attempt: Attempt) -> str:
    attempt_id = attempt.get("attempt_id") or "round"
    action = attempt.get("action") or "(unknown)"
    return (
        f"{attempt_id}: action={action}; outcome={one_line_outcome(attempt)}"
        f"{skills_marker(attempt)}"
    )


def effective_digest(attempt: Attempt) -> str:
    digest = (attempt.get("digest") or "").strip()
    if digest:
        return f"{_truncate(digest, DIGEST_MAX_CHARS)}{skills_marker(attempt)}"
    return format_digest_fallback(attempt)


REDUNDANT_TERMINAL_PREFIXES: tuple[str, ...] = (
    "KERNEL_BENCH_CORRECT:",
    "KERNEL_BENCH_COMPILED:",
    "KERNEL_BENCH_IS_HACK:",
    "KERNEL_BENCH_SPEEDUP:",
    "KERNEL_BENCH_RUNTIME:",
    "KERNEL_BENCH_REF_RUNTIME:",
)


def drop_redundant_terminal_lines(text: str) -> str:
    kept = [
        ln for ln in (text or "").splitlines()
        if not ln.strip().startswith(REDUNDANT_TERMINAL_PREFIXES)
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def format_attempt_full(
    attempt: Attempt,
    *,
    include_code: bool = True,
    progress: str | None = None,
    reasoning_cap_tokens: int | None = None,
) -> str:
    terminal_items = attempt.get("terminal") or []
    terminal_text = "\n\n".join(terminal_items).strip() or "(no terminal output)"
    metrics_summary = format_execution_metrics_summary(attempt.get("metrics"))
    reasoning_text = str(attempt.get("reasoning") or "(none)")
    attempt_id = attempt.get("attempt_id") or "round"
    action = attempt.get("action") or "(unknown)"
    skills_line = format_skills_in_play(attempt)

    if not include_code:
        terminal_text = drop_redundant_terminal_lines(terminal_text) or "(none beyond the metrics above)"
        terminal_text = _truncate(terminal_text, OUTCOMES_TERMINAL_MAX_CHARS)
        reasoning_text = _truncate(reasoning_text, OUTCOMES_REASONING_MAX_CHARS)
        sections = [f"### {attempt_id}", f"Action: {action}"]
        if skills_line is not None:
            sections.append(f"Skills in play: {skills_line}")
        if progress:
            sections.append(f"Progress: {progress}")
        sections.append(f"Result: {metrics_summary or '(no metrics)'}")
        if reasoning_text and reasoning_text != "(none)":
            sections.extend(["Reasoning:", reasoning_text])
        sections.extend(["Terminal:", terminal_text])
    else:
        reasoning_text = cap_reasoning(reasoning_text, reasoning_cap_tokens)
        code_text = (attempt.get("code") or "(no code captured)").strip()
        if metrics_summary:
            terminal_text = f"{metrics_summary}\n{terminal_text}"
        sections = [
            f"### {attempt_id}",
            f"Action: {action}",
        ]
        if skills_line is not None:
            sections.append(f"Skills in play: {skills_line}")
        if progress:
            sections.append(f"Progress: {progress}")
        sections.extend([
            f"Reasoning: {reasoning_text}",
            "Code:",
            code_text,
            "",
            "Terminal:",
            terminal_text,
        ])
    return "\n".join(sections)


def render_attempts_full(
    attempts: list[Attempt],
    *,
    include_code: bool = True,
    all_attempts: list[Attempt] | None = None,
    is_lower_better: bool = False,
    reasoning_cap_tokens: int | None = None,
) -> str:
    if not attempts:
        return "(no prior attempts yet)"
    labels: dict[int, str] = {}
    if all_attempts:
        for i, attempt in enumerate(all_attempts):
            labels[id(attempt)] = label_attempt_progress(
                attempt, all_attempts[:i], is_lower_better=is_lower_better
            )
    return "\n\n".join(
        format_attempt_full(
            a,
            include_code=include_code,
            progress=labels.get(id(a)),
            reasoning_cap_tokens=reasoning_cap_tokens,
        )
        for a in attempts
    )


def _has_scorable_mlebench_score(attempt: Attempt) -> bool:
    metrics = attempt.get("metrics") or {}
    if metrics.get("extract_ok") is False:
        return False
    score = metrics.get("mlebench_score")
    if score is None:
        return False
    try:
        float(score)
    except (TypeError, ValueError):
        return False
    return True


def find_best_scored_attempt(
    history: list[Attempt],
    *,
    is_lower_better: bool,
) -> Attempt | None:
    candidates = [a for a in history if _has_scorable_mlebench_score(a)]
    if not candidates:
        return None

    def _score(attempt: Attempt) -> float:
        return float(attempt.get("metrics", {}).get("mlebench_score"))

    return min(candidates, key=_score) if is_lower_better else max(candidates, key=_score)


def format_best_attempt_results(attempt: Attempt) -> str:
    metrics = attempt.get("metrics") or {}
    attempt_id = attempt.get("attempt_id") or "round"
    iteration = attempt.get("iteration")
    parts: list[str] = [f"{attempt_id} (attempt={iteration})"]
    score = metrics.get("mlebench_score")
    if score is not None:
        parts.append(f"mlebench_score={float(score):.6g}")
    tier = metrics.get("leaderboard_tier")
    if tier:
        parts.append(f"leaderboard_tier={tier}")
    rank = metrics.get("leaderboard_rank")
    if rank is not None:
        parts.append(f"leaderboard_rank={rank}")
    val_ok = metrics.get("submission_validation_ok")
    if val_ok is not None:
        parts.append(f"submission_validation_ok={val_ok}")
    return "; ".join(parts)


def primary_score(attempt: Attempt) -> tuple[str, float] | None:
    metrics = attempt.get("metrics") or {}
    if metrics.get("extract_ok") is False:
        return None
    score = metrics.get("mlebench_score")
    if score is not None:
        try:
            return ("mlebench_score", float(score))
        except (TypeError, ValueError):
            return None
    if metrics.get("correct") is False:
        return None
    if metrics.get("compiled") is False:
        return None
    speedup = metrics.get("speedup")
    if speedup is not None:
        try:
            return ("speedup", float(speedup))
        except (TypeError, ValueError):
            return None
    return None


def score_is_better(candidate: float, baseline: float, *, is_lower_better: bool) -> bool:
    return candidate < baseline if is_lower_better else candidate > baseline


def label_attempt_progress(
    attempt: Attempt,
    prior_attempts: list[Attempt],
    *,
    is_lower_better: bool,
) -> str:
    current = primary_score(attempt)
    if current is None:
        return "No progress"
    metric_name, cur_val = current
    best_prior: float | None = None
    for prior in prior_attempts:
        scored = primary_score(prior)
        if scored is None or scored[0] != metric_name:
            continue
        val = scored[1]
        if best_prior is None or score_is_better(val, best_prior, is_lower_better=is_lower_better):
            best_prior = val
    if best_prior is None:
        return "Progress"
    if score_is_better(cur_val, best_prior, is_lower_better=is_lower_better):
        return "Progress"
    return "No progress"


BEST_EVAL_FEEDBACK_EMPTY = "(none yet)"
CANDIDATE_CODE_MARKER = "candidate_code:\n"


def format_best_eval_feedback(
    *,
    iteration: int,
    metrics_line: str,
    evaluation_output: str,
    candidate_code: str | None = None,
) -> str:
    code = (candidate_code or "").strip() or "(none)"
    eval_out = (evaluation_output or "").strip() or "(none)"
    metrics = (metrics_line or "").strip() or "(none)"
    return (
        f"attempt={iteration}\n"
        f"metrics: {metrics}\n"
        f"evaluation_output:\n{eval_out}\n"
        f"candidate_code:\n{code}"
    )


def best_eval_metrics_only(best_eval_feedback: str | None) -> str:
    text = (best_eval_feedback or "").strip()
    if not text or text == BEST_EVAL_FEEDBACK_EMPTY:
        return BEST_EVAL_FEEDBACK_EMPTY
    attempt = metrics = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("attempt="):
            attempt = stripped
        elif stripped.startswith("metrics:"):
            metrics = stripped[len("metrics:"):].strip()
        if attempt and metrics:
            break
    if not attempt and not metrics:
        return BEST_EVAL_FEEDBACK_EMPTY
    return " | ".join(part for part in (attempt, metrics) if part)


def best_eval_candidate_code(best_eval_feedback: str | None) -> str:
    text = (best_eval_feedback or "").strip()
    if not text or text == BEST_EVAL_FEEDBACK_EMPTY:
        return ""
    idx = text.find(CANDIDATE_CODE_MARKER)
    if idx < 0:
        return ""
    code = text[idx + len(CANDIDATE_CODE_MARKER):].strip()
    return "" if code == "(none)" else code
