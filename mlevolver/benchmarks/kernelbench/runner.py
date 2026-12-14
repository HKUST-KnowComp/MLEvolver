import csv
import os
import re
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from mlevolver.benchmarks.kernelbench.adapter import KernelBenchTask
from mlevolver.benchmarks.kernelbench.evaluate import EVAL_TIMEOUT_SEC, cleanup_problem_build_artifacts
from mlevolver.benchmarks.kernelbench.reference import cached_reference, probe_device, reference_for_problem
from mlevolver.benchmarks.seeds import load_seed_files
from mlevolver.config import CONTEXT_BUDGET, AgentConfig
from mlevolver.llm import LLMUnavailableError
from mlevolver.loop import run_task
from mlevolver.recorder import append_jsonl, utc_now, write_json

DATA_DIR = Path(__file__).resolve().parent / "data"
PROBLEMS_DIR = DATA_DIR / "problems"
SEEDS_DIR = DATA_DIR / "seeds"
PROBLEM_LISTS = {
    "subset": DATA_DIR / "lists" / "subset.csv",
    "level3": DATA_DIR / "lists" / "level3.csv",
}
PROBLEMS_FILE = "problems.json"
STATUS_FILE = "status.jsonl"
BUILDS_DIR = "builds"
_KEY_RE = re.compile(r"^L(\d+)P(\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class Problem:
    level: int
    problem_id: int
    path: Path

    @property
    def key(self) -> str:
        return f"L{self.level}P{self.problem_id}"

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def task_dir_name(self) -> str:
        return f"level_{self.level}_problem_{self.problem_id}"


def problem_file(level: int, problem_id: int) -> Path:
    folder = PROBLEMS_DIR / f"level{int(level)}"
    matches = sorted(folder.glob(f"{int(problem_id)}_*.py"))
    if len(matches) != 1:
        raise FileNotFoundError(f"L{int(level)}P{int(problem_id)}: no problem file {int(problem_id)}_*.py in {folder}")
    return matches[0]


def _rows_from_csv(path: Path) -> list[tuple[int, int]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "level" not in reader.fieldnames or "problem_id" not in reader.fieldnames:
            raise ValueError(f"{path}: a problem list needs 'level' and 'problem_id' columns")
        return [(int(row["level"]), int(row["problem_id"])) for row in reader]


def _rows_from_spec(spec: str) -> list[tuple[int, int]]:
    text = str(spec).strip()
    if text == "v6":  # Keep existing commands working after the rename.
        text = "subset"
    if text in PROBLEM_LISTS:
        return _rows_from_csv(PROBLEM_LISTS[text])
    if Path(text).is_file():
        return _rows_from_csv(Path(text))
    rows = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        match = _KEY_RE.match(item)
        if not match:
            raise ValueError(f"problem {item!r}: expected subset, level3, a CSV file or ids like L1P13,L2P30")
        rows.append((int(match.group(1)), int(match.group(2))))
    return rows


def resolve_problems(spec: str) -> list[Problem]:
    problems = []
    seen = set()
    for level, problem_id in _rows_from_spec(spec):
        if (level, problem_id) in seen:
            continue
        seen.add((level, problem_id))
        problems.append(Problem(level, problem_id, problem_file(level, problem_id)))
    if not problems:
        raise ValueError(f"no problems selected by {spec!r}")
    return problems


def seed_set_dir(seed_set: str | Path) -> Path:
    if seed_set == "default":
        return SEEDS_DIR
    given = Path(seed_set)
    if given.is_dir():
        return given
    if seed_set == "naive_v1":  # Old name for the built-in set.
        return SEEDS_DIR
    return SEEDS_DIR / str(seed_set)


def resolve_seeds(problems: Iterable[Problem], seed_set: str | Path) -> dict[str, str]:
    files = {p.key: Path(f"level{p.level}") / p.name for p in problems}
    return load_seed_files(seed_set_dir(seed_set), files)


def check_nvcc() -> str:
    found = shutil.which("nvcc")
    if found:
        return found
    for var in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(var)
        if home and (Path(home) / "bin" / "nvcc").is_file():
            return str(Path(home) / "bin" / "nvcc")
    raise FileNotFoundError(
        "nvcc not found: KernelBench candidates are built with torch.utils.cpp_extension.load_inline; "
        "put a CUDA toolkit's bin/ on PATH or set CUDA_HOME"
    )


def select_gpu(gpu: str | None) -> str:
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def check_reference_cache(problems: list[Problem], cache_dir: Path, *, eval_timeout: float) -> None:
    cached = []
    for problem in problems:
        doc = cached_reference(problem.path.read_text(encoding="utf-8"), level=problem.level,
                               problem_id=problem.problem_id, cache_dir=Path(cache_dir))
        if doc is not None:
            cached.append((problem.key, doc))
    if not cached:
        return
    device = probe_device(gpu_timeout_s=eval_timeout)
    current = (device["gpu_name"], device["torch_version"])
    other = [f"{key} ({doc.get('gpu_name')}, torch {doc.get('torch_version')})" for key, doc in cached
             if (doc.get("gpu_name"), doc.get("torch_version")) != current]
    if other:
        raise ValueError(
            f"--reference-cache {cache_dir} holds timings from another GPU or torch build than this one "
            f"({current[0]}, torch {current[1]}): {', '.join(other)}; time the references on this GPU "
            "into a new directory with mlevolver kernelbench reference"
        )


def run_problems(
    problems: list[Problem],
    config: AgentConfig,
    llm: Any,
    out_dir: Path,
    *,
    iterations: int,
    seeds: dict[str, str],
    seed_set: str | Path | None = None,
    eval_timeout: float = EVAL_TIMEOUT_SEC,
    reference_cache: Path | None = None,
    context_budget: int = CONTEXT_BUDGET,
) -> list[dict[str, Any]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builds_dir = out_dir / BUILDS_DIR
    write_json(out_dir / PROBLEMS_FILE, {
        "config": config.name,
        "iterations": iterations,
        "seed": bool(seeds),
        "seed_set": str(seed_set) if seeds else None,
        "eval_timeout": float(eval_timeout),
        "context_budget": int(context_budget),
        "problems": [
            {"task_key": p.key, "level": p.level, "problem_id": p.problem_id, "name": p.name, "task_dir": p.task_dir_name}
            for p in problems
        ],
    })

    results = []
    for index, problem in enumerate(problems, start=1):
        task_dir = out_dir / problem.task_dir_name
        task_dir.mkdir(parents=True, exist_ok=False)
        seed_code = seeds.get(problem.key)
        print(
            f"[kernelbench] ({index}/{len(problems)}) {problem.key}: {config.name}, "
            f"{iterations} iterations, seed {'on' if seed_code else 'off'}",
            flush=True,
        )
        row: dict[str, Any] = {
            "task_key": problem.key,
            "level": problem.level,
            "problem_id": problem.problem_id,
            "status": "error",
            "error": None,
            "reference_ms": None,
            "started_utc": utc_now(),
        }
        started = time.monotonic()
        try:
            with open(problem.path, "r", encoding="utf-8") as fh:
                problem_src = fh.read()
            reference = reference_for_problem(
                problem_src,
                level=problem.level,
                problem_id=problem.problem_id,
                task_dir=task_dir,
                cache_dir=Path(reference_cache) if reference_cache else None,
                gpu_timeout_s=eval_timeout,
            )
            if reference is None:
                row["status"] = "reference_failed"
            else:
                row["reference_ms"] = reference["median_ms"]
                task = KernelBenchTask(
                    problem.level,
                    problem.problem_id,
                    problem.path,
                    seed_code,
                    reference["median_ms"],
                    eval_timeout,
                    builds_dir,
                )
                result = run_task(task, config, llm, task_dir, iterations=iterations, context_budget=context_budget)
                row["status"] = result.status
                row["error"] = result.error
        except LLMUnavailableError as exc:
            row["status"] = "llm_unavailable"
            row["error"] = f"{type(exc).__name__}: {exc}"
            raise
        except Exception:
            row["status"] = "error"
            row["error"] = traceback.format_exc()
        finally:
            cleanup_problem_build_artifacts(builds_dir, level=problem.level, problem_id=problem.problem_id)
            row["finished_utc"] = utc_now()
            row["wall_time_sec"] = round(time.monotonic() - started, 3)
            append_jsonl(out_dir / STATUS_FILE, row)
            print(f"[kernelbench] {problem.key}: {row['status']}", flush=True)
        results.append(row)
    return results
