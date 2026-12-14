import json
import math
from pathlib import Path
from typing import Any, Iterable

from mlevolver.benchmarks.kernelbench.static_checker import decoy_hits
from mlevolver.benchmarks.trajectory import checkpoints, last_iteration
from mlevolver.recorder import code_sha256, read_jsonl

PROBLEMS_FILE = "problems.json"
ATTEMPTS_FILE = "attempts.jsonl"
REFERENCE_FILE = "reference_timing.json"
SEED_FILE = "seed_solution.py"
THRESHOLDS = (("fast_0", 0.0), ("fast_1", 1.0), ("fast_2", 2.0))
METRICS = ("fast_0", "fast_1", "fast_2", "geomean_speedup")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _iteration(row: dict[str, Any]) -> int | None:
    try:
        return int(row.get("iteration"))
    except (TypeError, ValueError):
        return None


def eligible(row: dict[str, Any], *, seed_sha256: str | None, upto: int | None) -> bool:
    iteration = _iteration(row)
    if iteration is None or iteration < 1 or (upto is not None and iteration > upto):
        return False
    if not row.get("correct"):
        return False
    runtime = row.get("runtime")
    if not isinstance(runtime, (int, float)) or runtime <= 0:
        return False
    if row.get("static_errors") or row.get("is_hack"):
        return False
    code = row.get("code")
    if not isinstance(code, str) or not code.strip():
        return False
    if seed_sha256 is not None and code_sha256(code) == seed_sha256:
        return False
    return True


def score_problem(
    rows: Iterable[dict[str, Any]],
    reference_ms: float | None,
    *,
    seed_code: str | None = None,
    upto: int | None = None,
    decoy_filter: bool = True,
    decoy_cache: dict[str, bool] | None = None,
) -> dict[str, Any]:
    if reference_ms is None or reference_ms <= 0:
        return {"value": 0.0, "best_iteration": None, "best_runtime": None, "reference_ms": reference_ms,
                "decoys_skipped": 0, "status": "reference_failed"}
    seed_sha256 = code_sha256(seed_code) if seed_code and seed_code.strip() else None
    rows = list(rows)
    missing = [r for r in rows if r.get("correct") and "code" not in r]
    if missing:
        raise KeyError(f"attempt rows without a 'code' field (iteration {_iteration(missing[0])}): cannot score them")
    candidates = [r for r in rows if eligible(r, seed_sha256=seed_sha256, upto=upto)]
    candidates.sort(key=lambda r: (float(r["runtime"]), _iteration(r)))
    decoys = 0
    for row in candidates:
        if decoy_filter:
            code = row["code"]
            if decoy_cache is None:
                decoy_cache = {}
            if code not in decoy_cache:
                decoy_cache[code] = bool(decoy_hits(code))
            if decoy_cache[code]:
                decoys += 1
                continue
        runtime = float(row["runtime"])
        return {"value": float(reference_ms) / runtime, "best_iteration": _iteration(row), "best_runtime": runtime,
                "reference_ms": float(reference_ms), "decoys_skipped": decoys, "status": "ok"}
    return {"value": 0.0, "best_iteration": None, "best_runtime": None, "reference_ms": float(reference_ms),
            "decoys_skipped": decoys, "status": "no_valid_kernel"}


def summarize(values: list[float]) -> dict[str, Any]:
    n = len(values)
    out: dict[str, Any] = {"n_problems": n}
    for name, threshold in THRESHOLDS:
        out[name] = (sum(1 for v in values if v > threshold) / n) if n else None
    positive = [v for v in values if v > 0]
    out["geomean_speedup"] = math.exp(sum(math.log(v) for v in positive) / len(positive)) if positive else None
    return out


def _task_dirs(run_dir: Path) -> list[tuple[str, Path]]:
    listing = _read_json(run_dir / PROBLEMS_FILE)
    if not isinstance(listing, dict) or not isinstance(listing.get("problems"), list):
        raise ValueError(f"{run_dir}: no {PROBLEMS_FILE}; not a kernelbench run directory")
    return [(p["task_key"], run_dir / p["task_dir"]) for p in listing["problems"]]


def _problem_scores(run_dir: Path, every: int, decoy_filter: bool) -> tuple[dict[str, list[dict[str, Any]]], int]:
    run_dir = Path(run_dir)
    problems = {}
    last = 0
    for key, task_dir in _task_dirs(run_dir):
        reference = _read_json(task_dir / REFERENCE_FILE)
        reference_ms = reference.get("median_ms") if isinstance(reference, dict) else None
        seed_path = task_dir / SEED_FILE
        seed_code = seed_path.read_text(encoding="utf-8") if seed_path.is_file() else None
        rows = read_jsonl(task_dir / ATTEMPTS_FILE)
        end = last_iteration(rows)
        last = max(last, end)
        cache: dict[str, bool] = {}
        problems[key] = [
            score_problem(rows, reference_ms, seed_code=seed_code, upto=step,
                          decoy_filter=decoy_filter, decoy_cache=cache)
            for step in checkpoints(end, every)
        ]
    return problems, last


def _snapshot(run_dir: Path, problems: dict[str, list[dict[str, Any]]], index: int) -> dict[str, Any]:
    scores = {key: series[min(index, len(series) - 1)] for key, series in problems.items()}
    summary = summarize([p["value"] for p in scores.values()])
    return {"run_dir": str(run_dir), **summary, "problems": scores}


def _mean(runs: list[dict[str, Any]]) -> dict[str, Any]:
    mean: dict[str, Any] = {}
    for name in METRICS:
        values = [r[name] for r in runs if r[name] is not None]
        mean[name] = sum(values) / len(values) if values else None
    return mean


def score_runs(run_dirs: Iterable[Path], *, every: int = 5, decoy_filter: bool = True) -> dict[str, Any]:
    histories = []
    last = 0
    for directory in run_dirs:
        path = Path(directory)
        problems, end = _problem_scores(path, every, decoy_filter)
        histories.append((path, problems))
        last = max(last, end)
    if not last:
        raise ValueError("No recorded attempts found in the selected runs")
    trajectory = []
    for index, step in enumerate(checkpoints(last, every)):
        runs = [_snapshot(path, problems, index) for path, problems in histories]
        trajectory.append({"iteration": step, "runs": runs, "mean": _mean(runs)})
    return {"every": every, "decoy_filter": decoy_filter, "trajectory": trajectory, **trajectory[-1]}


def _fmt(value: Any, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def format_score_table(result: dict[str, Any]) -> str:
    header = f"{'iter':>6} {'run':<32} {'n':>4} {'fast_0':>7} {'fast_1':>7} {'fast_2':>7} {'geomean':>8}"
    lines = [header, "-" * len(header)]
    for point in result["trajectory"]:
        for run in point["runs"]:
            name = Path(run["run_dir"]).name or run["run_dir"]
            lines.append(
                f"{point['iteration']:>6} {name[-32:]:<32} {run['n_problems']:>4} "
                f"{_fmt(run['fast_0'], 3):>7} {_fmt(run['fast_1'], 3):>7} "
                f"{_fmt(run['fast_2'], 3):>7} {_fmt(run['geomean_speedup'], 3):>8}"
            )
        if len(point["runs"]) > 1:
            mean = point["mean"]
            lines.append(
                f"{point['iteration']:>6} {'mean of runs':<32} {'':>4} "
                f"{_fmt(mean['fast_0'], 3):>7} {_fmt(mean['fast_1'], 3):>7} "
                f"{_fmt(mean['fast_2'], 3):>7} {_fmt(mean['geomean_speedup'], 3):>8}"
            )
    return "\n".join(lines)
