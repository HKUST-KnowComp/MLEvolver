from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from mlevolver.benchmarks.mlebench.data import PACKAGE_DATA
from mlevolver.benchmarks.trajectory import checkpoints, last_iteration
from mlevolver.recorder import read_jsonl

THRESHOLDS_CSV = PACKAGE_DATA / "thresholds.csv"

CHANCE_ANCHORS: dict[str, float] = {
    "detecting-insults-in-social-commentary": 0.5,
    "random-acts-of-pizza": 0.5,
    "tabular-playground-series-may-2022": 0.5,
    "plant-pathology-2020-fgvc7": 0.5,
    "mlsp-2013-birds": 0.5,
    "the-icml-2013-whale-challenge-right-whale-redux": 0.5,
    "aerial-cactus-identification": 0.5,
    "histopathologic-cancer-detection": 0.5,
    "jigsaw-toxic-comment-classification-challenge": 0.5,
    "ranzcr-clip-catheter-line-classification": 0.5,
    "siim-isic-melanoma-classification": 0.5,
    "tabular-playground-series-dec-2021": 0.5646,
    "text-normalization-challenge-english-language": 0.93326,
    "text-normalization-challenge-russian-language": 0.87501,
    "tweet-sentiment-extraction": 0.5932,
    "us-patent-phrase-to-phrase-matching": 0.0,
    "aptos2019-blindness-detection": 0.0,
}

TRIVIAL_LOSS_ANCHORS: dict[str, float] = {
    "leaf-classification": 4.103,
    "spooky-author-identification": 1.084,
    "lmsys-chatbot-arena": 1.096,
    "nomad2018-predict-transparent-conductors": 0.2116,
    "statoil-iceberg-classifier-challenge": 0.69314,
    "denoising-dirty-documents": 0.26461,
    "dog-breed-identification": 4.78463,
    "dogs-vs-cats-redux-kernels-edition": 0.69315,
    "new-york-city-taxi-fare-prediction": 10.02934,
}

MLE_BENCH_COMPLEXITY: dict[str, str] = {
    "detecting-insults-in-social-commentary": "low",
    "leaf-classification": "low",
    "nomad2018-predict-transparent-conductors": "low",
    "plant-pathology-2020-fgvc7": "low",
    "random-acts-of-pizza": "low",
    "spooky-author-identification": "low",
    "tabular-playground-series-dec-2021": "low",
    "tabular-playground-series-may-2022": "low",
    "denoising-dirty-documents": "low",
    "mlsp-2013-birds": "low",
    "the-icml-2013-whale-challenge-right-whale-redux": "low",
    "aerial-cactus-identification": "low",
    "aptos2019-blindness-detection": "low",
    "dog-breed-identification": "low",
    "dogs-vs-cats-redux-kernels-edition": "low",
    "histopathologic-cancer-detection": "low",
    "jigsaw-toxic-comment-classification-challenge": "low",
    "new-york-city-taxi-fare-prediction": "low",
    "ranzcr-clip-catheter-line-classification": "low",
    "siim-isic-melanoma-classification": "low",
    "text-normalization-challenge-english-language": "low",
    "text-normalization-challenge-russian-language": "low",
    "lmsys-chatbot-arena": "medium",
    "tweet-sentiment-extraction": "medium",
    "us-patent-phrase-to-phrase-matching": "medium",
    "statoil-iceberg-classifier-challenge": "medium",
}

DIFFICULTY_WEIGHTS: dict[str, float] = {"low": 1.0, "medium": 2.0}
MEDALS = ("gold", "silver", "bronze")


@lru_cache(maxsize=1)
def load_thresholds() -> dict[str, dict[str, str]]:
    with THRESHOLDS_CSV.open(encoding="utf-8", newline="") as fh:
        return {row["competition_id"].strip(): row for row in csv.DictReader(fh) if row.get("competition_id")}


def normalize_score_c(score: float | None, competition_id: str) -> float | None:
    if score is None:
        return None
    try:
        s = float(score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(s):
        return None
    if competition_id in TRIVIAL_LOSS_ANCHORS:
        trivial = TRIVIAL_LOSS_ANCHORS[competition_id]
        return 1.0 - (s / trivial) if trivial > 0 else None
    if competition_id in CHANCE_ANCHORS:
        span = 1.0 - CHANCE_ANCHORS[competition_id]
        return (s - CHANCE_ANCHORS[competition_id]) / span if span > 0 else None
    return None


def c_at_gold(competition_id: str) -> float | None:
    row = load_thresholds().get(competition_id)
    if row is None:
        return None
    return normalize_score_c(float(row["gold_threshold"]), competition_id)


def gns(score: float | None, competition_id: str) -> float | None:
    c = normalize_score_c(score, competition_id)
    gold = c_at_gold(competition_id)
    if c is None or gold is None or gold <= 0:
        return None
    return 100.0 * c / gold


def weight(competition_id: str) -> float:
    tier = MLE_BENCH_COMPLEXITY.get(competition_id)
    if tier is None:
        raise ValueError(f"no MLE-Bench complexity tier for {competition_id!r}")
    return DIFFICULTY_WEIGHTS[tier]


def medal(competition_id: str, score: float | None) -> str:
    row = load_thresholds().get(competition_id)
    if row is None:
        raise ValueError(f"no medal thresholds for {competition_id!r}")
    if score is None or not math.isfinite(float(score)):
        return "none"
    s = float(score)
    lower = (row.get("better") or "").strip().lower() == "lower"
    for name in MEDALS:
        cut = float(row[f"{name}_threshold"])
        if (s <= cut) if lower else (s >= cut):
            return name
    return "none"


def _task_dirs(run_dir: Path) -> dict[str, Path]:
    run_dir = Path(run_dir)
    if (run_dir / "attempts.jsonl").is_file():
        return {run_dir.name: run_dir}
    return {p.name: p for p in sorted(run_dir.iterdir()) if (p / "attempts.jsonl").is_file()}


def score_task(rows: list[dict[str, Any]], competition_id: str, *, upto: int) -> dict[str, Any]:
    best_share: float | None = None
    best_score: float | None = None
    best_iteration: int | None = None
    graded = 0
    for row in rows:
        it = int(row.get("iteration") or 0)
        if not 1 <= it <= upto or row.get("matches_seed"):
            continue
        score = row.get("mlebench_score")
        if score is None or row.get("submission_validation_ok") is False:
            continue
        share = gns(score, competition_id)
        if share is None:
            continue
        graded += 1
        if best_share is None or share > best_share:
            best_share, best_score, best_iteration = share, float(score), it
    return {
        "gns": best_share if best_share is not None else 0.0,
        "best_score": best_score,
        "best_iteration": best_iteration,
        "graded_attempts": graded,
    }


def score_runs(
    run_dirs: list[str | Path],
    *,
    every: int = 5,
    competitions: list[str] | None = None,
) -> dict[str, Any]:
    keep = set(competitions) if competitions else None
    histories = []
    last = 0
    for run_dir in run_dirs:
        for cid, task_dir in _task_dirs(Path(run_dir)).items():
            if keep is not None and cid not in keep:
                continue
            if c_at_gold(cid) is None:
                raise ValueError(f"no GNS anchor or gold threshold for {cid!r}")
            rows = read_jsonl(task_dir / "attempts.jsonl")
            end = last_iteration(rows)
            last = max(last, end)
            series = []
            for step in checkpoints(end, every):
                row = score_task(rows, cid, upto=step)
                row["run"] = str(run_dir)
                row["medal"] = medal(cid, row["best_score"])
                series.append(row)
            histories.append((cid, series))

    if not last:
        raise ValueError("No recorded attempts found for the selected competitions")
    trajectory = []
    for index, step in enumerate(checkpoints(last, every)):
        per_comp: dict[str, list[dict[str, Any]]] = {}
        for cid, series in histories:
            per_comp.setdefault(cid, []).append(series[min(index, len(series) - 1)])
        trajectory.append({"iteration": step, **_aggregate(per_comp)})
    return {
        "weighting": "complexity",
        "combine": "mean",
        "every": every,
        "run_dirs": [str(d) for d in run_dirs],
        "trajectory": trajectory,
        **trajectory[-1],
    }


def _aggregate(per_comp: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    table: dict[str, dict[str, Any]] = {}
    num = den = any_medals = gold_medals = 0.0
    for cid in sorted(per_comp):
        runs = per_comp[cid]
        w = weight(cid)
        value = sum(r["gns"] for r in runs) / len(runs)
        scores = [r["best_score"] for r in runs if r["best_score"] is not None]
        best_score = sum(scores) / len(scores) if scores else None
        any_m = sum(r["medal"] != "none" for r in runs) / len(runs)
        gold_m = sum(r["medal"] == "gold" for r in runs) / len(runs)
        table[cid] = {
            "gns": value,
            "weight": w,
            "best_score": best_score,
            "medal": None,
            "any_medal": any_m,
            "gold_medal": gold_m,
            "runs": runs,
        }
        num += value * w
        den += w
        any_medals += any_m
        gold_medals += gold_m
    n = len(table)
    return {
        "competitions": table,
        "gns": num / den if den else None,
        "medals": {
            "competitions": n,
            "any": any_medals,
            "gold": gold_medals,
            "any_rate": any_medals / n if n else None,
            "gold_rate": gold_medals / n if n else None,
        },
    }


def format_report(result: dict[str, Any]) -> str:
    lines = [
        f"weighting={result['weighting']} combine={result['combine']} runs={len(result['run_dirs'])}",
        f"{'iter':>6} {'n':>4} {'GNS':>8} {'medal rate':>12} {'gold rate':>12}",
    ]
    for point in result["trajectory"]:
        medals = point["medals"]
        if medals["competitions"]:
            lines.append(
                f"{point['iteration']:>6} {medals['competitions']:>4} {point['gns']:>8.2f} "
                f"{medals['any_rate']:>12.1%} {medals['gold_rate']:>12.1%}"
            )
    lines.extend([
        "",
        f"Competition results at iteration {result['iteration']}",
        f"{'competition':<52} {'w':>3} {'gns':>8} {'best_score':>12} {'any':>5} {'gold':>5}",
    ])
    for cid, row in result["competitions"].items():
        score = "none" if row["best_score"] is None else f"{row['best_score']:.6g}"
        lines.append(
            f"{cid:<52} {row['weight']:>3.0f} {row['gns']:>8.2f} {score:>12} "
            f"{row['any_medal']:>5.2f} {row['gold_medal']:>5.2f}"
        )
    m = result["medals"]
    total = "none" if result["gns"] is None else f"{result['gns']:.2f}"
    lines.append(f"GNS {total} over {m['competitions']} competitions")
    if m["competitions"]:
        lines.append(
            f"medal rate {m['any_rate']:.1%}, gold rate {m['gold_rate']:.1%}"
        )
    return "\n".join(lines)
