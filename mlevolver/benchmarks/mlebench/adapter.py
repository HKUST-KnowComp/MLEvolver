from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from mlevolver.benchmarks.mlebench.data import (
    PRIVATE_DIR,
    PUBLIC_DIR,
    RAW_DIR,
    competition_dir,
    find_train_csv,
)
from mlevolver.benchmarks.mlebench.execution import run_solution, write_solution_py
from mlevolver.benchmarks.mlebench.grading import (
    GradeResult,
    TierResult,
    augment_task_text_for_mlebench,
    format_mlebench_metric_direction_line,
    grade,
    is_lower_better,
    leaderboard_tier,
    load_grader_name,
    validate_submission,
)
from mlevolver.config import MLEBENCH_SETTINGS
from mlevolver.history import Attempt, find_best_scored_attempt, format_best_attempt_results
from mlevolver.loop import Evaluation
from mlevolver.prompts import CODER_SYSTEM_PROMPT, PROMOTER_SYSTEM_PROMPT, SKILL_WRITER_SYSTEM_PROMPT
from mlevolver.skills.writer import skill_writer_gate as writer_gate

MLE_CODER_APPENDIX = """
## Kaggle/MLE requirements
1) Script must write `submission.csv` in current working directory.
2) `submission.csv` must match sample submission schema (columns + row count).
3) Grading uses `submission.csv`, not stdout.
4) Stdout is optional; use stderr only for hard errors.
5) If required CSVs are missing, fail gracefully while still writing a valid `submission.csv` when shape is known.
6) Data paths and file layout are specified in the user task section.
"""

MLE_CODER_SYSTEM_PROMPT = CODER_SYSTEM_PROMPT + MLE_CODER_APPENDIX

CLOSING_INSTRUCTION = (
    "Output exactly ONE fenced ```python block containing a complete `solution.py` "
    "for this MLE benchmark."
)

SEED_NOTE_OK = (
    "NOTE: attempt 0 is a provided starting solution (a valid, deliberately naive "
    "solution.py). It was not written by you; evolve it."
)
SEED_NOTE_FAILED = (
    "NOTE: attempt 0 is a provided starting solution (a deliberately naive solution.py). It "
    "was not written by you, and it did not produce a graded submission in this run "
    "({status}); see the output below."
)
SEED_NOTE_GRADED_WITH_ERROR = (
    "NOTE: attempt 0 is a provided starting solution (a deliberately naive solution.py). It "
    "was not written by you; evolve it. Its submission was graded, but the run itself ended "
    "with an error ({status}); see the output below."
)
SEED_DIGEST_PREFIX = "attempt 0: provided starting solution (not written by the agent)"
SEED_OOM_MARKERS = ("MemoryError", "CUDA out of memory", "OutOfMemoryError")

RUN_TIMEOUT_SEC = 3600
SOLUTION_THREAD_ENV = {
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "NUMEXPR_NUM_THREADS": "2",
    "LOKY_MAX_CPU_COUNT": "4",
}
SOLUTION_HIDDEN_ENV = ("LLM_API_KEY", "EMBED_API_KEY", "OPENAI_API_KEY", "KAGGLE_KEY", "KAGGLE_USERNAME")
CREDENTIAL_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET")
CREDENTIAL_PARTS = ("SECRET", "PASSWORD", "CREDENTIAL")
CREDENTIAL_PREFIXES = ("KAGGLE_", "AWS_")

_ARCHIVE_SUFFIXES = (".zip", ".7z", ".gz", ".tgz", ".tar", ".rar", ".bz2", ".xz")
_MAX_LISTED_FOLDER_ENTRIES = 20
_SNIPPET_EXTS = (".csv", ".json", ".parquet", ".md", ".txt")
_REASONING_COMMENT_RE = re.compile(r"#\s*<reasoning>\s*(.*?)\s*</reasoning>", re.IGNORECASE | re.DOTALL)
_RECORD_KEYS = (
    "mlebench_score",
    "leaderboard_rank",
    "leaderboard_tier",
    "process_exit",
    "timed_out",
    "submission_validation_ok",
)


def format_mlebench_best_metrics(
    *,
    submission_validation_ok: bool | None,
    mlebench_score: float | None,
    leaderboard_tier: str | None,
    process_exit: int | None,
) -> str:
    score_str = f"{float(mlebench_score):.6f}" if mlebench_score is not None else "none"
    return (
        f"submission_validation_ok={submission_validation_ok}, "
        f"mlebench_score={score_str}, "
        f"leaderboard_tier={leaderboard_tier or 'none'}, "
        f"process_exit={process_exit if process_exit is not None else 'none'}"
    )


def is_credential(name: str) -> bool:
    upper = name.upper()
    return (
        name in SOLUTION_HIDDEN_ENV
        or upper.endswith(CREDENTIAL_SUFFIXES)
        or upper.startswith(CREDENTIAL_PREFIXES)
        or any(part in upper for part in CREDENTIAL_PARTS)
    )


def build_iteration_context(
    *,
    iteration: int,
    iterations: int,
    history: list[Attempt],
    is_lower_better: bool,
    competition_id: str,
) -> str:
    cid = competition_id.strip()
    lines = [
        f"iteration={iteration}/{iterations}",
        format_mlebench_metric_direction_line(is_lower_better=is_lower_better, grader_name=load_grader_name(cid)),
    ]
    best = find_best_scored_attempt(history, is_lower_better=is_lower_better)
    if best is None:
        lines.append("best_prior_round: (none yet — no prior graded attempts)")
    else:
        lines.append(f"best_prior_round: {format_best_attempt_results(best)}")
    return "\n".join(lines)


def parse_reasoning_from_code(code: str | None) -> str | None:
    if not code:
        return None
    match = _REASONING_COMMENT_RE.search(code)
    if not match:
        return None
    return match.group(1).strip() or None


def best_tracker_updates(
    tracker: dict[str, Any],
    *,
    score: float | None,
    rank: int | None,
    is_lower_better: bool,
) -> tuple[dict[str, Any], str | None]:
    updates: dict[str, Any] = {}
    reason: str | None = None
    if score is not None:
        sc = float(score)
        prev = tracker.get("best_mlebench_score")
        if prev is None or (sc < prev if is_lower_better else sc > prev):
            updates["best_mlebench_score"] = sc
            reason = "improved_mlebench_score"
    if rank is not None and rank >= 0:
        prev_r = tracker.get("best_leaderboard_rank_seen")
        if prev_r is None or rank < prev_r:
            updates["best_leaderboard_rank_seen"] = rank
            if reason is None:
                reason = "improved_leaderboard_rank"
    return updates, reason


def _list_snippet_files(comp_dir: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    pub = comp_dir / PUBLIC_DIR
    for p in sorted(pub.iterdir()):
        if p.is_file() and p.suffix.lower() in _SNIPPET_EXTS:
            out.append((f"{PUBLIC_DIR}/{p.name}", p))
    listed_stems = {Path(name).stem for name, _p in out}
    for p in sorted(pub.iterdir()):
        if p.is_file() and p.suffix.lower() in _ARCHIVE_SUFFIXES:
            if p.stem not in listed_stems:
                out.append((f"{PUBLIC_DIR}/{p.name}", p))
        elif p.is_dir() and p.name != "images":
            entries = sorted(p.iterdir())
            out.append((f"{PUBLIC_DIR}/{p.name}/ ({len(entries)} entries)", p))
            if len(entries) <= _MAX_LISTED_FOLDER_ENTRIES:
                for q in entries:
                    out.append((f"{PUBLIC_DIR}/{p.name}/{q.name}" + ("/" if q.is_dir() else ""), q))
    for p in sorted(comp_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in _SNIPPET_EXTS:
            out.append((p.name, p))
    return out


def build_data_snippet(competition_id: str, comp_dir: Path) -> str:
    rel = f"../data/competitions/{competition_id}/"
    raw_rel = f"{rel}{RAW_DIR}/"
    priv_rel = f"{rel}{PRIVATE_DIR}/"
    pub_rel = f"{rel}{PUBLIC_DIR}/"
    lines = [
        f"**Kaggle competition id:** `{competition_id}`",
        f"**Benchmark data:** use **only** **`{pub_rel}`** for modeling "
        f"(`train.csv`/`train.json`, `test.csv`/`test.json`, "
        f"`sample_submission.csv`/`sampleSubmission.csv`, `DESCRIPTION.md`, and `images/` if present). "
        f"**Do not** read **`{raw_rel}`** or **`{priv_rel}`** for train/infer — `private/` can leak holdout labels.",
        f"**Root** (`{rel}`) may still hold `config.yaml` and other metadata.",
        "",
        "**Files (public/ + competition root):**",
    ]
    lines.extend(f"- `{display_name}`" for display_name, _path in _list_snippet_files(comp_dir))
    if (comp_dir / PUBLIC_DIR / "images").is_dir():
        lines.append(f"- `{PUBLIC_DIR}/images/` _(directory)_")
    train = find_train_csv(comp_dir)
    if train is not None:
        try:
            df = pd.read_csv(train, nrows=5)
            try:
                train_rel = train.relative_to(comp_dir).as_posix()
            except ValueError:
                train_rel = train.name
            lines.extend(["", f"**`{rel}{train_rel}` preview (first 5 rows):**", "```", df.to_string(), "```"])
        except Exception as exc:
            lines.append(f"\n(could not preview train.csv: {exc})")
    return "\n".join(lines)


def compose_task_for_run(competition_id: str, comp_dir: Path) -> str:
    parts = []
    desc_pub = comp_dir / PUBLIC_DIR / "DESCRIPTION.md"
    if desc_pub.is_file():
        parts.append("## Competition: DESCRIPTION.md (prepared)\n\n" + desc_pub.read_text(encoding="utf-8").strip())
    parts.append("## Competition: data index (auto)\n\n" + build_data_snippet(competition_id, comp_dir))
    parts.append(
        "## Leaderboard tier (printed automatically)\n\n"
        "After the governor grades `submission.csv`, it also computes a local "
        "**bronze / silver / gold** tier by comparing your score to the committed "
        "`mlebench/competitions/<id>/leaderboard.csv` (rank-based bands). "
        "This is **not** the official Kaggle leaderboard."
    )
    return "\n\n".join(parts)


def seed_eval_status(record: dict[str, Any]) -> str:
    if record.get("seed_eval_exception"):
        return "eval_error"
    if record.get("timed_out"):
        return "timed_out"
    rc = record.get("process_exit", 0)
    if isinstance(rc, int) and rc < 0:
        return "killed"
    if rc != 0:
        return "process_error"
    if record.get("submission_validation_ok") is False:
        return "invalid_submission"
    if record.get("mlebench_score") is None:
        return "grade_failed"
    return "ok"


def _empty_record(**extra: Any) -> dict[str, Any]:
    return {**{k: None for k in _RECORD_KEYS}, **extra}


class MLEBenchTask:
    settings = MLEBENCH_SETTINGS
    framing_key = "mlebench"

    def __init__(
        self,
        competition_id: str,
        *,
        data_dir: Path,
        workspace: Path,
        run_timeout: int = RUN_TIMEOUT_SEC,
        solution_gpus: str | None = None,
        sandbox: bool = True,
        seed_solution: str | None = None,
        hidden_env: Iterable[str] = (),
    ) -> None:
        self.competition_id = competition_id.strip()
        self.competition_dir = competition_dir(data_dir, self.competition_id)
        self.workspace = Path(workspace)
        self.run_timeout = int(run_timeout)
        self.solution_gpus = solution_gpus
        self.sandbox = sandbox
        self._seed_solution = seed_solution
        self.hidden_env = frozenset(hidden_env)
        self.identity = f"MLE-Bench competition {self.competition_id}"
        self.skill_source = self.competition_id
        self.task_key = self.competition_id
        self.is_lower_better = is_lower_better(self.competition_id)
        self._task_text: str | None = None

    def task_text(self) -> str:
        if self._task_text is None:
            composed = compose_task_for_run(self.competition_id, self.competition_dir)
            self._task_text = augment_task_text_for_mlebench(composed, self.competition_id)
        return self._task_text

    def coder_system_prompt(self) -> str:
        return MLE_CODER_SYSTEM_PROMPT

    def closing_instruction(self) -> str:
        return CLOSING_INSTRUCTION

    def skill_writer_system_prompt(self) -> str:
        return SKILL_WRITER_SYSTEM_PROMPT

    def promoter_system_prompt(self) -> str:
        return PROMOTER_SYSTEM_PROMPT

    def promotion_veto(self, skill: dict[str, Any]) -> str | None:
        return None

    def seed_solution(self) -> str | None:
        return self._seed_solution

    def solution_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in self.hidden_env and not is_credential(k)}
        env.update(SOLUTION_THREAD_ENV)
        env["CUDA_VISIBLE_DEVICES"] = self.solution_gpus if self.solution_gpus else "-1"
        return env

    def evaluate(self, code: str, iteration: int) -> Evaluation:
        write_solution_py(self.workspace, code)
        stale = self.workspace / "submission.csv"
        if stale.is_file():
            stale.unlink()
        result = run_solution(
            self.workspace, timeout_sec=self.run_timeout, env=self.solution_env(), sandbox=self.sandbox
        )
        val_ok, val_msg = validate_submission(self.workspace, self.competition_dir)
        if val_ok is not False:
            graded = grade(self.workspace, self.competition_dir, self.competition_id)
        else:
            graded = GradeResult(None, "mlebench grade skipped (submission validation failed)", skipped=True)
        score = float(graded.score) if graded.score is not None and not graded.failed else None
        tier: TierResult | None = None
        if score is not None:
            try:
                tier = leaderboard_tier(self.competition_id, score=score, is_lower_better=self.is_lower_better)
            except Exception as exc:
                tier = TierResult(score, -1, -1, math.nan, "none", f"leaderboard tier failed/skip: {exc}")
        terminal = (
            result.output_text
            + f"\n\n--- submission validation ---\n{val_msg}\n"
            + f"\n--- mlebench grade ---\n{graded.message}\n"
            + "\n--- leaderboard tier ---\n"
            + (tier.message if tier else "(skipped)")
        )
        tier_name = tier.tier if tier else None
        rank = tier.rank if tier else None
        metrics = {
            "extract_ok": True,
            "process_exit": result.returncode,
            "timed_out": result.timed_out,
            "submission_validation_ok": val_ok,
            "mlebench_score": score,
            "leaderboard_tier": tier_name,
        }
        record = {
            "mlebench_score": score,
            "leaderboard_rank": rank,
            "leaderboard_tier": tier_name,
            "process_exit": result.returncode,
            "timed_out": result.timed_out,
            "submission_validation_ok": val_ok,
        }
        line = format_mlebench_best_metrics(
            submission_validation_ok=val_ok,
            mlebench_score=score,
            leaderboard_tier=tier_name,
            process_exit=result.returncode,
        )
        return Evaluation(terminal, metrics, line, score=score, rank=rank, record=record)

    def extraction_failure(self, *, iteration: int, error: str, raw: str | None) -> Evaluation:
        terminal = (
            f"(iteration {iteration}) Could not extract Python fence: {error}\n"
            f"--- raw model output (truncated) ---\n{(raw or '')[:1200]}"
        )
        err = str(error) if error else None
        return Evaluation(terminal, {"extract_ok": False, "extract_error": err}, "", record=_empty_record(extract_error=err))

    def coder_failure(self, *, iteration: int, neutral_error: str) -> Evaluation:
        return Evaluation(
            neutral_error,
            {"extract_ok": False, "error": neutral_error},
            "",
            record=_empty_record(error=neutral_error),
        )

    def seed_exception(self, exc: BaseException) -> Evaluation:
        detail = f"{type(exc).__name__}: {exc}"
        metrics = {
            "extract_ok": True,
            "process_exit": None,
            "timed_out": None,
            "submission_validation_ok": None,
            "mlebench_score": None,
            "leaderboard_tier": None,
        }
        return Evaluation(
            f"seed_eval_exception: {detail}", metrics, "", record=_empty_record(seed_eval_exception=detail)
        )

    def seed_status(self, ev: Evaluation) -> str:
        return seed_eval_status(ev.record)

    def seed_retryable(self, ev: Evaluation, status: str) -> bool:
        if status in ("timed_out", "killed", "eval_error"):
            return True
        return status == "process_error" and any(m in (ev.terminal_text or "") for m in SEED_OOM_MARKERS)

    def seed_note(self, status: str, admitted: bool) -> str:
        if status == "ok":
            return SEED_NOTE_OK
        if admitted:
            return SEED_NOTE_GRADED_WITH_ERROR.format(status=status)
        return SEED_NOTE_FAILED.format(status=status)

    def seed_digest(self, ev: Evaluation, status: str, admitted: bool) -> str:
        if status != "ok" and admitted:
            return (
                f"{SEED_DIGEST_PREFIX} — {status}, but its submission was graded: mlebench "
                f"score {ev.metrics.get('mlebench_score')}"
            )
        if status == "ok":
            tier = ev.metrics.get("leaderboard_tier")
            return (
                f"{SEED_DIGEST_PREFIX} — valid submission, mlebench score "
                f"{ev.metrics.get('mlebench_score')}"
                + (f" (leaderboard tier {tier})" if tier else "")
            )
        lines = [ln for ln in (ev.terminal_text or "").strip().splitlines() if ln.strip()]
        detail = f": {lines[-1].strip()[:200]}" if lines else ""
        return f"{SEED_DIGEST_PREFIX} — {status}{detail}"

    def improves(self, tracker: dict[str, Any], ev: Evaluation) -> bool:
        updates, reason = best_tracker_updates(
            tracker, score=ev.score, rank=ev.rank, is_lower_better=self.is_lower_better
        )
        tracker.update(updates)
        return reason is not None

    def iteration_context(
        self,
        *,
        iteration: int,
        iterations: int,
        history: list[dict],
        incumbent: Evaluation | None,
        incumbent_attempt: dict | None,
        seeded: bool,
    ) -> str:
        if seeded:
            history = [incumbent_attempt] if incumbent_attempt is not None else []
        return build_iteration_context(
            iteration=iteration,
            iterations=iterations,
            history=history,
            is_lower_better=self.is_lower_better,
            competition_id=self.competition_id,
        )

    def reasoning_for_history(self, coder_meta: dict[str, Any] | None, code: str | None) -> str | None:
        return parse_reasoning_from_code(code)

    def skill_writer_gate(self, history: list[dict]) -> bool:
        return writer_gate(history)
