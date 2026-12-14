import glob
import io
import multiprocessing as mp
import os
import shutil
import signal
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from mlevolver.benchmarks.kernelbench.static_checker import validate_kernel_static

EVAL_TIMEOUT_SEC = 900.0
EVAL_OUTPUT_CAP_CHARS = 20000
EVAL_OUTPUT_CAP_HEAD_CHARS = 15000
EVAL_OUTPUT_CAP_TAIL_CHARS = 5000
EVAL_OUTPUT_CAP_MARKER_PHRASE = "chars truncated by the eval-output cap"

_JOIN_POLL_SEC = 1.0
_RESULT_EXIT_GRACE_SEC = 60.0
_RESULT_DRAIN_AFTER_EXIT_SEC = 10.0
_UNREADABLE_DETAIL_MAX_CHARS = 300
_TERM_GRACE_SEC = 5.0
_KILL_GRACE_SEC = 5.0


@dataclass
class KBEval:
    compiled: bool
    correct: bool
    is_hack: bool = False
    speedup: float | None = None
    runtime: float | None = None
    ref_runtime: float | None = None
    error_message: str | None = None
    terminal_output: str | None = None
    static_errors: list[str] = field(default_factory=list)
    runtime_stats: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


def cap_eval_output(text: str) -> str:
    if len(text) <= EVAL_OUTPUT_CAP_CHARS:
        return text
    removed = len(text) - EVAL_OUTPUT_CAP_HEAD_CHARS - EVAL_OUTPUT_CAP_TAIL_CHARS
    return (
        text[:EVAL_OUTPUT_CAP_HEAD_CHARS]
        + f"\n[... {removed} {EVAL_OUTPUT_CAP_MARKER_PHRASE} ...]\n"
        + text[len(text) - EVAL_OUTPUT_CAP_TAIL_CHARS:]
    )


def compute_speedup(baseline_runtime: float, runtime: float | None) -> float | None:
    if runtime is None or runtime <= 0 or baseline_runtime <= 0:
        return None
    return float(baseline_runtime / runtime)


def problem_build_name_prefix(level: int, problem_id: int) -> str:
    return f"l{int(level)}_p{int(problem_id)}_"


def remove_build_dir(build_dir: Path) -> None:
    build_dir = Path(build_dir)
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)


def cleanup_problem_build_artifacts(builds_dir: Path, *, level: int, problem_id: int) -> None:
    builds_dir = Path(builds_dir)
    if not builds_dir.is_dir():
        return
    prefix = problem_build_name_prefix(level, problem_id)
    for path in list(builds_dir.iterdir()):
        if path.is_dir() and path.name.startswith(prefix):
            shutil.rmtree(path, ignore_errors=True)


def _precompile_candidate(kb_eval: Any, candidate_code: str, build_dir: str | None) -> str | None:
    if not build_dir:
        return None
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            kb_eval.load_custom_model(candidate_code, {}, build_dir)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _assemble_terminal_output(terminal_stdout: str, terminal_stderr: str) -> str:
    return "\n".join(
        chunk.strip()
        for chunk in (
            f"[stdout]\n{terminal_stdout}" if terminal_stdout.strip() else "",
            f"[stderr]\n{terminal_stderr}" if terminal_stderr.strip() else "",
        )
        if chunk
    )


def _agent_error(metadata: dict) -> str | None:
    error = (
        metadata.get("compilation_error")
        or metadata.get("runtime_error")
        or metadata.get("correctness_issue")
    ) or None
    if error is not None:
        error = str(error) or None
    return error


def run_kernelbench_eval(payload: dict[str, Any]) -> dict[str, Any]:
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    precompile_error: str | None = None
    try:
        from mlevolver.benchmarks.kernelbench import eval as kb_eval

        precompile_error = _precompile_candidate(
            kb_eval, payload["candidate_code"], payload.get("build_dir"))
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            result = kb_eval.eval_kernel_against_ref(
                payload["reference_code"],
                payload["candidate_code"],
                build_dir=payload.get("build_dir"),
            )
    except Exception as exc:
        return {
            "ok": False,
            "worker_error": f"kernelbench evaluation error: {type(exc).__name__}: {exc}",
        }

    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    compiled = bool(result.compiled)
    terminal_stdout = stdout_capture.getvalue()
    terminal_stderr = stderr_capture.getvalue()
    if precompile_error and not compiled:
        terminal_stdout = (
            f"{terminal_stdout}\n"
            f"[Eval] Compiler output from the initial build:\n{precompile_error}"
        )
    terminal_output = _assemble_terminal_output(terminal_stdout, terminal_stderr)
    return {
        "ok": True,
        "compiled": compiled,
        "correct": bool(result.correctness),
        "runtime": result.runtime,
        "runtime_stats": dict(result.runtime_stats or {}),
        "error": _agent_error(metadata),
        "compilation_error": bool(metadata.get("compilation_error")),
        "infra_failure": metadata.get("infra_failure"),
        "terminal_output": terminal_output or None,
    }


def kernelbench_eval_worker(payload: dict[str, Any], out_queue: Any) -> None:
    out_queue.put(run_kernelbench_eval(payload))


def _process_descendants(pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for entry in glob.glob("/proc/[0-9]*"):
        try:
            child = int(os.path.basename(entry))
            with open(f"{entry}/stat") as fh:
                ppid = int(fh.read().split(") ", 1)[1].split()[1])
        except Exception:
            continue
        children.setdefault(ppid, []).append(child)

    seen: set[int] = set()
    stack = [pid]
    while stack:
        for kid in children.get(stack.pop(), []):
            if kid not in seen:
                seen.add(kid)
                stack.append(kid)
    return seen


def _kill_eval_process_tree(proc: "mp.process.BaseProcess") -> None:
    pid = proc.pid
    doomed = (_process_descendants(pid) | {pid}) if pid else set()
    for target in sorted(doomed):
        try:
            os.kill(target, signal.SIGTERM)
        except Exception:
            pass
    try:
        proc.terminate()
    except Exception:
        pass
    proc.join(timeout=_TERM_GRACE_SEC)
    if proc.is_alive():
        try:
            proc.kill()
        except Exception:
            pass
        proc.join(timeout=_KILL_GRACE_SEC)


def _close_parent_queue_writer(out_queue: Any) -> None:
    writer = getattr(out_queue, "_writer", None)
    if writer is None:
        return
    try:
        writer.close()
    except Exception:
        pass


class _EvalResultReader:

    def __init__(self, out_queue: Any) -> None:
        self.done = threading.Event()
        self.has_result = False
        self.result: Any = None
        self.error: Optional[BaseException] = None
        self._queue = out_queue
        threading.Thread(target=self._run, name="eval-result-reader", daemon=True).start()

    def _run(self) -> None:
        try:
            self.result = self._queue.get()
            self.has_result = True
        except BaseException as exc:
            self.error = exc
        finally:
            self.done.set()


def _reap_after_result(proc: "mp.process.BaseProcess") -> None:
    proc.join(timeout=_RESULT_EXIT_GRACE_SEC)
    if proc.is_alive():
        _kill_eval_process_tree(proc)


def evaluate_in_subprocess(
    target_worker: Callable,
    payload: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=target_worker, args=(payload, out_queue), daemon=True)
    proc.start()
    _close_parent_queue_writer(out_queue)

    reader = _EvalResultReader(out_queue)
    started = time.monotonic()
    while True:
        if not reader.done.is_set():
            reader.done.wait(timeout=_JOIN_POLL_SEC)
        else:
            proc.join(timeout=_JOIN_POLL_SEC)
        if reader.has_result:
            _reap_after_result(proc)
            return reader.result
        if not proc.is_alive():
            break
        if time.monotonic() - started > float(timeout_s):
            _kill_eval_process_tree(proc)
            return {
                "ok": False,
                "worker_error": f"evaluation timeout after {timeout_s}s",
            }

    reader.done.wait(timeout=_RESULT_DRAIN_AFTER_EXIT_SEC)
    if reader.has_result:
        return reader.result
    worker_error = f"evaluation worker exited with code {proc.exitcode}"
    error = reader.error
    if error is not None and not isinstance(error, (EOFError, OSError)):
        detail = f"{type(error).__name__}: {error}"
        if len(detail) > _UNREADABLE_DETAIL_MAX_CHARS:
            detail = detail[:_UNREADABLE_DETAIL_MAX_CHARS] + "..."
        worker_error += f" (result unreadable: {detail})"
    return {"ok": False, "worker_error": worker_error}


def build_eval_result(payload: dict[str, Any], reference_ms: float | None) -> KBEval:
    if not payload.get("ok", False):
        return KBEval(
            compiled=False,
            correct=False,
            error_message=str(payload.get("worker_error") or "kernelbench evaluation failed"),
        )

    compiled = bool(payload.get("compiled", False))
    correct = bool(payload.get("correct", False))
    runtime = payload.get("runtime")
    runtime_stats = payload.get("runtime_stats") if isinstance(payload.get("runtime_stats"), dict) else {}

    terminal_output = payload.get("terminal_output")
    if not isinstance(terminal_output, str) or not terminal_output.strip():
        terminal_output = None
    agent_terminal_output = (
        cap_eval_output(terminal_output) if terminal_output is not None else None
    )

    try:
        runtime_value = float(runtime) if runtime is not None and float(runtime) >= 0 else None
    except Exception:
        runtime_value = None

    speedup = None
    if correct and runtime_value is not None and reference_ms is not None:
        speedup = compute_speedup(float(reference_ms), runtime_value)

    error_message = None
    if not correct:
        error_message = payload.get("error")
        if error_message is not None:
            error_message = str(error_message) or None

    metadata = {}
    if payload.get("compilation_error"):
        metadata["compilation_error"] = True
    if payload.get("infra_failure"):
        metadata["infra_failure"] = payload["infra_failure"]

    return KBEval(
        compiled=compiled,
        correct=correct,
        is_hack=False,
        speedup=speedup,
        runtime=runtime_value,
        ref_runtime=float(reference_ms) if reference_ms is not None else None,
        error_message=error_message,
        terminal_output=agent_terminal_output,
        runtime_stats=dict(runtime_stats),
        metadata=metadata,
    )


def evaluate_candidate(
    code: str,
    *,
    reference_code: str,
    reference_ms: float | None,
    build_dir: Path,
    timeout_s: float = EVAL_TIMEOUT_SEC,
) -> KBEval:
    normalized = code.strip()
    if not normalized:
        return KBEval(
            compiled=False,
            correct=False,
            error_message="empty candidate code",
        )

    valid, static_errors, _ = validate_kernel_static(normalized, backend="cuda", precision="fp32")
    if not valid:
        error_text = "; ".join(static_errors) if static_errors else "static check failed"
        return KBEval(
            compiled=False,
            correct=False,
            is_hack=True,
            error_message=f"static_check_failed: {error_text}",
            static_errors=list(static_errors),
        )

    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference_code": reference_code,
        "candidate_code": normalized,
        "build_dir": str(build_dir),
    }
    try:
        result = evaluate_in_subprocess(kernelbench_eval_worker, payload, float(timeout_s))
    finally:
        remove_build_dir(build_dir)
    return build_eval_result(result, reference_ms)
