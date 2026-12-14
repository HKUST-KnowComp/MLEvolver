from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from mlebench.grade_helpers import InvalidSubmissionError
from mlevolver.benchmarks.mlebench.data import (
    PRIVATE_DIR,
    RecipeError,
    find_sample_submission_csv,
    import_recipe_callable,
    load_recipe_config,
    recipe_dir,
)

LOWER_BETTER_GRADER_SUBSTRINGS = (
    "rmsle",
    "rmse",
    "msle",
    "mae",
    "mse",
    "logloss",
    "log_loss",
    "log-loss",
    "cross-entropy",
    "cross_entropy",
    "loss",
    "error",
)
LOWER_BETTER_FILE_SUBSTRINGS = (
    "root_mean_squared_log_error",
    "mean_squared_log_error",
    "logarithmic loss",
    "log loss",
    "log_loss",
    "mean_squared_error",
    "root mean squared logarithmic error",
    "rmsle",
    "rmse",
    "mae",
)


@dataclass(frozen=True)
class GradeResult:
    score: float | None
    message: str
    skipped: bool = False
    failed: bool = False


@dataclass(frozen=True)
class TierResult:
    score: float
    n_teams: int
    rank: int
    top_percent: float
    tier: str
    message: str


def load_grader_name(competition_id: str) -> str | None:
    try:
        cfg = load_recipe_config(competition_id)
    except (RecipeError, OSError, yaml.YAMLError):
        return None
    grader = cfg.get("grader")
    if not isinstance(grader, dict):
        return None
    name = grader.get("name")
    return name.strip() if isinstance(name, str) and name.strip() else None


def is_lower_better(competition_id: str) -> bool:
    cid = competition_id.strip()
    if not cid:
        return False
    grader_name = load_grader_name(cid)
    if grader_name:
        n = grader_name.lower()
        return any(k in n for k in LOWER_BETTER_GRADER_SUBSTRINGS)
    for rel in ("grade.py", "description.md"):
        path = recipe_dir(cid) / rel
        if path.is_file() and any(k in path.read_text(encoding="utf-8").lower() for k in LOWER_BETTER_FILE_SUBSTRINGS):
            return True
    return False


def format_mlebench_metric_direction_line(*, is_lower_better: bool, grader_name: str | None = None) -> str:
    metric_label = grader_name.strip() if grader_name and grader_name.strip() else "mlebench_score"
    if is_lower_better:
        return f"metric_direction: lower is better (minimize {metric_label})"
    return f"metric_direction: higher is better (maximize {metric_label})"


def format_mlebench_metric_direction_section(competition_id: str) -> str:
    cid = competition_id.strip()
    metric_label = load_grader_name(cid) or "mlebench_score"
    if is_lower_better(cid):
        direction = "lower is better — **minimize** this score"
    else:
        direction = "higher is better — **maximize** this score"
    return (
        "## Scoring metric (MLE-Bench)\n\n"
        f"**Graded metric:** `{metric_label}` (reported as `mlebench_score` in execution feedback).\n"
        f"**Direction:** {direction}.\n"
        "When comparing attempts, prefer the better score in this direction; "
        "`best_prior_round` in iteration context uses the same rule."
    )


def augment_task_text_for_mlebench(task_text: str, competition_id: str | None) -> str:
    base = (task_text or "").strip()
    if not competition_id or not competition_id.strip():
        return base
    section = format_mlebench_metric_direction_section(competition_id.strip())
    if section in base:
        return base
    if base:
        return f"{base}\n\n{section}"
    return section


def validate_submission(workspace: Path, comp_dir: Path | None) -> tuple[bool | None, str]:
    if comp_dir is None or not comp_dir.is_dir():
        return None, "skipped (no competition directory)"
    sample_path = find_sample_submission_csv(comp_dir)
    if sample_path is None or not sample_path.is_file():
        return None, "skipped (no sample_submission.csv)"
    sub_path = workspace / "submission.csv"
    if not sub_path.is_file():
        return False, "submission.csv missing in workspace"
    try:
        sub = pd.read_csv(sub_path)
        sample = pd.read_csv(sample_path)
    except Exception as exc:
        return False, f"failed to read CSV: {exc}"
    if list(sub.columns) != list(sample.columns):
        return False, f"column mismatch: got {list(sub.columns)} expected {list(sample.columns)}"
    if len(sub) != len(sample):
        return False, f"row count mismatch: submission {len(sub)} vs sample_submission {len(sample)}"
    return True, "submission.csv matches sample_submission shape"


def _grade_fn_ref(competition_id: str) -> str | None:
    try:
        grader = load_recipe_config(competition_id).get("grader")
    except RecipeError:
        return None
    if isinstance(grader, dict):
        fn = grader.get("grade_fn")
        if isinstance(fn, str) and fn.strip():
            return fn.strip()
    return None


def _answers_path(comp_dir: Path) -> Path | None:
    for p in (comp_dir / PRIVATE_DIR / "test.csv", comp_dir / PRIVATE_DIR / "answers.csv"):
        if p.is_file():
            return p
    return None


def grade(workspace: Path, comp_dir: Path, competition_id: str) -> GradeResult:
    sub_path = workspace / "submission.csv"
    if not sub_path.is_file():
        return GradeResult(None, "mlebench grade skipped: no workspace/submission.csv", skipped=True)
    dotted = _grade_fn_ref(competition_id)
    if not dotted:
        return GradeResult(
            None,
            "mlebench grade skipped: no grader (set grader in config.yaml or use a vendored mlebench recipe)",
            skipped=True,
        )
    answers_path = _answers_path(comp_dir)
    if answers_path is None:
        return GradeResult(
            None,
            "mlebench grade skipped: no answers file "
            "(dataset.answers in config.yaml, or private/test.csv / private/answers.csv)",
            skipped=True,
        )
    try:
        grade_fn = import_recipe_callable(dotted, role="grader")
        score_f = float(grade_fn(pd.read_csv(sub_path), pd.read_csv(answers_path)))
    except InvalidSubmissionError as exc:
        return GradeResult(None, f"mlebench grade failed (invalid submission): {exc}", failed=True)
    except RecipeError as exc:
        return GradeResult(None, f"mlebench grade failed (import): {exc}", failed=True)
    except Exception as exc:
        return GradeResult(None, f"mlebench grade failed: {exc}", failed=True)
    if not math.isfinite(score_f):
        return GradeResult(
            None,
            f"mlebench grade failed: the metric is undefined for this submission "
            f"(score={score_f}); constant or degenerate predictions?",
            failed=True,
        )
    return GradeResult(score_f, f"mlebench grade: score={score_f:.6g} (answers={answers_path.name})")


def _tier_cutoffs(n_teams: int) -> tuple[int, int, int]:
    if n_teams <= 0:
        return 0, 0, 0
    if n_teams <= 99:
        bronze = math.ceil(0.40 * n_teams)
        silver = math.ceil(0.20 * n_teams)
        gold = math.ceil(0.10 * n_teams)
    elif n_teams <= 249:
        bronze = math.ceil(0.40 * n_teams)
        silver = math.ceil(0.20 * n_teams)
        gold = 10
    elif n_teams <= 999:
        bronze = 100
        silver = 50
        gold = 10 + math.ceil(0.002 * n_teams)
    else:
        bronze = math.ceil(0.10 * n_teams)
        silver = math.ceil(0.05 * n_teams)
        gold = 10 + math.ceil(0.002 * n_teams)
    return tuple(max(0, min(n_teams, int(c))) for c in (bronze, silver, gold))


def tier_from_rank(rank: int, *, n_teams: int) -> str:
    bronze, silver, gold = _tier_cutoffs(n_teams)
    if rank <= gold and gold > 0:
        return "gold"
    if rank <= silver and silver > 0:
        return "silver"
    if rank <= bronze and bronze > 0:
        return "bronze"
    return "none"


def leaderboard_tier(competition_id: str, *, score: float, is_lower_better: bool) -> TierResult:
    path = recipe_dir(competition_id) / "leaderboard.csv"
    if not path.is_file():
        raise FileNotFoundError(f"leaderboard.csv not found: {path}")
    df = pd.read_csv(path)
    if "score" not in df.columns:
        raise ValueError(f"leaderboard.csv missing `score` column: {competition_id}")
    scores = pd.to_numeric(df["score"], errors="coerce").dropna()
    n_teams = int(len(scores))
    if n_teams == 0:
        return TierResult(score, 0, 0, float("nan"), "none", "leaderboard empty (no numeric scores)")
    strictly_better = (scores < score).sum() if is_lower_better else (scores > score).sum()
    rank = int(strictly_better) + 1
    tier = tier_from_rank(rank, n_teams=n_teams)
    top_percent = 100.0 * (rank / n_teams)
    msg = (
        f"leaderboard tier: rank={rank}/{n_teams} (top~{top_percent:.2f}%), "
        f"is_lower_better={is_lower_better}, tier={tier}"
    )
    return TierResult(float(score), n_teams, rank, top_percent, tier, msg)
