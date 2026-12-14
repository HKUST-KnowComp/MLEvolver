import time
from typing import Any

import numpy as np
import torch

_SIDE_STREAM_TOL_MS = 0.08
_SIDE_STREAM_TOL_FRAC = 0.1


def clear_l2_cache(device: torch.device | str = "cuda"):
    dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device=device)
    dummy.fill_(42)
    del dummy


def get_timing_function(method: str = "cuda_event") -> callable:
    print(
        f"[Profiling] Using timing method: {method}"
    )
    if method == "cuda_event":
        return time_execution_with_cuda_event
    raise ValueError(f"Unsupported timing method: {method}")


def time_execution_with_cuda_event(
    kernel_fn: callable,
    args: list[Any],
    num_warmup: int = 5,
    num_trials: int = 10,
    discard_first: int = 1,
    verbose: bool = True,
    device: torch.device = None,
) -> list[float]:
    if device is None:
        if verbose:
            print(f"Using current device: {torch.cuda.current_device()}")
        device = torch.cuda.current_device()

    with torch.cuda.device(device):
        for _ in range(num_warmup):
            kernel_fn(*args)
            torch.cuda.synchronize(device=device)

        torch.cuda.empty_cache()

        print(f"[Profiling] Using device: {device} {torch.cuda.get_device_name(device)}, warm up {num_warmup}, trials {num_trials}"
        )

        elapsed_times: list[float] = []
        join_waits: list[float] = []
        join_floors: list[float] = []

        for trial in range(num_trials + discard_first):
            torch.cuda.synchronize(device=device)

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            clear_l2_cache(device=device)

            start_event.record()
            _ = kernel_fn(*args)
            end_event.record()

            end_event.synchronize()
            end_done = time.perf_counter()

            torch.cuda.synchronize(device=device)

            drained = time.perf_counter()
            torch.cuda.synchronize(device=device)
            idle = time.perf_counter()
            if trial >= discard_first:
                join_waits.append((drained - end_done) * 1e3)
                join_floors.append((idle - drained) * 1e3)

            elapsed_time_ms = start_event.elapsed_time(end_event)

            if trial >= discard_first:
                if verbose:
                    logical_idx = trial - discard_first + 1
                    print(f"Trial {logical_idx}: {elapsed_time_ms:.3g} ms")
                elapsed_times.append(elapsed_time_ms)

        if elapsed_times and len(join_waits) == len(elapsed_times):
            floor_ms = float(np.median(join_floors))
            outstanding_ms = float(np.median(join_waits)) - floor_ms
            tol_ms = max(_SIDE_STREAM_TOL_MS, _SIDE_STREAM_TOL_FRAC * float(np.median(elapsed_times)))
            if outstanding_ms > tol_ms:
                print("[Timing] GPU work on another stream was still running after the timed window; the reported time includes it.")
                elapsed_times = [t + max(0.0, w - floor_ms) for t, w in zip(elapsed_times, join_waits)]

    return elapsed_times


def get_timing_stats(elapsed_times: list[float], device: torch.device = None) -> dict:
    stats = {
        "mean": float(f"{np.mean(elapsed_times):.3g}"),
        "std": float(f"{np.std(elapsed_times):.3g}"),
        "min": float(f"{np.min(elapsed_times):.3g}"),
        "max": float(f"{np.max(elapsed_times):.3g}"),
        "median": float(f"{np.median(elapsed_times):.3g}"),
        "num_trials": len(elapsed_times),
    }

    if device:
        stats["hardware"] = torch.cuda.get_device_name(device=device)
        stats["device"] = str(device)

    return stats


def runtime_from_stats(stats: dict | None, default: float | None = None) -> float | None:
    if not isinstance(stats, dict):
        return None
    for key in ("median", "mean"):
        value = stats.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return default


def measure_ref_program_time(
    ref_arch_src: str,
    num_warmup: int = 5,
    num_trials: int = 100,
    discard_first: int = 1,
    device: torch.device | None = None,
    precision: str = "fp32",
) -> dict | None:
    from mlevolver.benchmarks.kernelbench.eval import (
        get_torch_dtype_from_string,
        load_original_model_and_inputs,
        set_seed,
    )

    try:
        context = {}
        Model, get_init_inputs, get_inputs = load_original_model_and_inputs(
            ref_arch_src, context
        )
        with torch.no_grad():
            if device is None:
                device = torch.device("cuda:0")
            elif isinstance(device, str):
                device = torch.device(device)
            elif isinstance(device, int):
                device = torch.device(f"cuda:{device}")
            torch.cuda.set_device(device)

            torch.cuda.synchronize(device=device)
            set_seed(42)
            inputs = get_inputs()
            set_seed(42)
            init_inputs = get_init_inputs()

            precision_dtype = get_torch_dtype_from_string(precision)
            inputs = [
                x.to(device=device, dtype=precision_dtype) if isinstance(x, torch.Tensor) else x
                for x in inputs
            ]
            init_inputs = [
                x.to(device=device, dtype=precision_dtype) if isinstance(x, torch.Tensor) else x
                for x in init_inputs
            ]

            model = Model(*init_inputs)
            model = model.to(device=device, dtype=precision_dtype)

            torch.cuda.synchronize(device=device)

            timing_fn = get_timing_function("cuda_event")
            elapsed_times = timing_fn(
                model,
                inputs,
                num_warmup=num_warmup,
                num_trials=num_trials,
                discard_first=discard_first,
                verbose=False,
                device=device,
            )
            return get_timing_stats(elapsed_times, device=device)
    except Exception as e:
        print(f"[Eval] Error in Measuring Performance: {e}")
        return None
