import hashlib
import json
from pathlib import Path
from typing import Any

from mlevolver.benchmarks.kernelbench.evaluate import EVAL_TIMEOUT_SEC, evaluate_in_subprocess
from mlevolver.recorder import utc_now, write_json

REFERENCE_FILE = "reference_timing.json"


def _measure_in_child(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        import torch

        from mlevolver.benchmarks.kernelbench.timing import measure_ref_program_time, runtime_from_stats

        torch.backends.cudnn.benchmark = False
        device = torch.device("cuda:0")
        stats = measure_ref_program_time(payload["problem_src"], device=device)
        if stats is None:
            return {"ok": False, "worker_error": "reference timing failed"}
        median_ms = runtime_from_stats(stats)
        if median_ms is None or median_ms <= 0:
            return {"ok": False, "worker_error": f"reference timing gave no usable median: {stats}"}
        return {
            "ok": True,
            "median_ms": float(median_ms),
            "stats": stats,
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
    except Exception as exc:
        return {"ok": False, "worker_error": f"reference timing error: {type(exc).__name__}: {exc}"}


def reference_worker(payload: dict[str, Any], out_queue: Any) -> None:
    out_queue.put(_measure_in_child(payload))


def device_worker(payload: dict[str, Any], out_queue: Any) -> None:
    try:
        import torch

        out_queue.put({"ok": True, "gpu_name": torch.cuda.get_device_name(torch.device("cuda:0")),
                       "torch_version": torch.__version__})
    except Exception as exc:
        out_queue.put({"ok": False, "worker_error": f"{type(exc).__name__}: {exc}"})


def probe_device(*, gpu_timeout_s: float = EVAL_TIMEOUT_SEC) -> dict[str, str]:
    result = evaluate_in_subprocess(device_worker, {}, float(gpu_timeout_s))
    if not result.get("ok"):
        raise ValueError(f"cannot read this GPU's name to check the reference cache: {result.get('worker_error')}")
    return {"gpu_name": result["gpu_name"], "torch_version": result["torch_version"]}


def measure_reference(problem_src: str, *, gpu_timeout_s: float = EVAL_TIMEOUT_SEC) -> dict | None:
    result = evaluate_in_subprocess(reference_worker, {"problem_src": problem_src}, float(gpu_timeout_s))
    if not result.get("ok"):
        print(f"[kernelbench] reference timing failed: {result.get('worker_error')}", flush=True)
        return None
    return {
        "median_ms": result["median_ms"],
        "stats": result["stats"],
        "gpu_name": result["gpu_name"],
        "torch_version": result["torch_version"],
        "cuda_version": result["cuda_version"],
        "measured_utc": utc_now(),
    }


def _read_cached(path: Path, ref_sha256: str) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("ref_sha256") != ref_sha256:
        return None
    median_ms = doc.get("median_ms")
    if not isinstance(median_ms, (int, float)) or median_ms <= 0:
        return None
    return doc


def _ref_sha256(problem_src: str) -> str:
    return hashlib.sha256(problem_src.encode("utf-8")).hexdigest()


def _cache_file(cache_dir: Path, level: int, problem_id: int) -> Path:
    return Path(cache_dir) / f"level_{int(level)}_problem_{int(problem_id)}.json"


def cached_reference(problem_src: str, *, level: int, problem_id: int, cache_dir: Path) -> dict | None:
    return _read_cached(_cache_file(cache_dir, level, problem_id), _ref_sha256(problem_src))


def reference_for_problem(
    problem_src: str,
    *,
    level: int,
    problem_id: int,
    task_dir: Path,
    cache_dir: Path | None = None,
    gpu_timeout_s: float = EVAL_TIMEOUT_SEC,
) -> dict | None:
    ref_sha256 = _ref_sha256(problem_src)
    task_file = Path(task_dir) / REFERENCE_FILE
    cache_file = _cache_file(cache_dir, level, problem_id) if cache_dir else None
    doc = _read_cached(task_file, ref_sha256)
    if doc is not None:
        return doc
    if cache_file is not None:
        doc = _read_cached(cache_file, ref_sha256)
        if doc is not None:
            write_json(task_file, doc)
            return doc
    measured = measure_reference(problem_src, gpu_timeout_s=gpu_timeout_s)
    if measured is None:
        return None
    doc = {"level": int(level), "problem_id": int(problem_id), "ref_sha256": ref_sha256, **measured}
    write_json(task_file, doc)
    if cache_file is not None:
        write_json(cache_file, doc)
    return doc
