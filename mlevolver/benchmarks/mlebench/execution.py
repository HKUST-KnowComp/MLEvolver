from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mlevolver.benchmarks.mlebench.sandbox import (
    landlock_abi,
    sandbox_unavailable_message,
    solution_sandbox_for,
)

TRUNCATE_HEAD_LINES = 10
TRUNCATE_TAIL_LINES = 10
TRUNCATE_LINE_THRESHOLD = 40
MAX_OUTPUT_CHARS = 12_000
SOLUTION_MEMORY_LIMIT_GIB = 64
SOLUTION_WALL_CLOCK_MULTIPLIER = 6.0
AUTO_INSTALL_MAX_ATTEMPTS = 5
AUTO_INSTALL_TIMEOUT_SEC = 600
_DISTRIBUTION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_PACKAGE_MAP = {
    "pil": "pillow",
    "pil.image": "pillow",
    "pillow": "pillow",
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "sklearn": "scikit-learn",
    "bs4": "beautifulsoup4",
}


@dataclass(frozen=True)
class ExecutionResult:
    returncode: int
    stdout: str
    stderr: str
    output_text: str
    timed_out: bool
    script_path: Path


def _normalize_package_name(name: str) -> str:
    n = (name or "").strip()
    if not n:
        return n
    return _PACKAGE_MAP.get(n.lower(), n)


def _extract_missing_module_name(stderr: str, stdout: str) -> str | None:
    text = ((stderr or "") + "\n" + (stdout or "")).strip()
    if not text:
        return None
    m = re.search(r"No module named ['\"]([^'\"]+)['\"]", text)
    if m:
        return _normalize_package_name(m.group(1).strip().split(".", 1)[0])
    m = re.search(r"pip install\s+([A-Za-z0-9_.-]+)", text, flags=re.IGNORECASE)
    if m:
        return _normalize_package_name(m.group(1))
    lowered = text.lower()
    if (
        "could not import pil.image" in lowered
        or "pillow not found" in lowered
        or "missing pillow library" in lowered
    ):
        return "pillow"
    return None


def _cpu_budget_announcement(returncode: int, cpu_seconds: int) -> str:
    if returncode != -24:
        return ""
    return (
        "\n\n=== RUN ABORTED: CPU BUDGET EXHAUSTED ==="
        f"\n(the solution used its entire budget of {cpu_seconds} CPU-seconds and was"
        " stopped, so no submission.csv was produced and this attempt scores nothing."
        "\nThis counts CPU time actually consumed, not elapsed time -- waiting for a core or"
        " for IO is free, and running on several cores spends the budget proportionally"
        " faster. To fit it: subsample the training data, cut folds, estimators or epochs,"
        " drop an expensive search, or choose a cheaper model. Writing submission.csv early"
        " means a partial result survives.)"
    )


def _memory_announcement(returncode: int, combined: str, limit_bytes: int) -> str:
    if returncode == 0:
        return ""
    gib = limit_bytes // 1024**3 if limit_bytes else None
    cap = f"{gib} GiB" if gib else "the host's available memory"
    if "MemoryError" in combined:
        return (
            f"\n\n=== RUN ABORTED: OUT OF MEMORY ==="
            f"\n(the solution exceeded the per-solution memory limit of {cap} and raised"
            " MemoryError, so no submission.csv was produced. The traceback above shows the"
            " allocation that failed."
            "\nCommon cause: densifying a high-cardinality column, e.g. pd.get_dummies on a"
            " column with many distinct values builds a rows x distinct-values matrix of"
            " mostly zeros. Use integer codes, a sparse matrix, hashing, or target encoding"
            " instead; process large frames in chunks; and prefer float32/int32 over float64.)"
        )
    if returncode == -24:
        return ""
    alloc_failed = any(m in combined for m in ("bad_alloc", "Cannot allocate memory",
                                                "out of memory", "Out of memory"))
    if returncode < 0 and returncode != -9 and not alloc_failed:
        sig = -returncode
        return (
            f"\n\n=== RUN ABORTED: CRASHED (signal {sig}) ==="
            "\n(the solution process died on a signal before finishing. This was not the"
            " memory limit: read the error output above for the cause, e.g. a native library"
            " aborting or a segmentation fault.)"
        )
    if returncode < 0:
        sig = -returncode
        return (
            f"\n\n=== RUN ABORTED: KILLED (signal {sig}) ==="
            f"\n(the solution was killed by the operating system and produced no"
            " submission.csv. On this host that means it exhausted memory: each solution may"
            f" use at most {cap}."
            "\nReduce peak memory. The usual culprit is materialising a dense matrix from a"
            " high-cardinality categorical column; prefer integer codes, sparse matrices or"
            " hashing, read large files in chunks, and downcast to float32/int32.)"
        )
    return ""


def _chain_preexec(*fns: Callable[[], None] | None) -> Callable[[], None] | None:
    chained = [f for f in fns if f is not None]
    if not chained:
        return None

    def _run() -> None:
        for f in chained:
            f()

    return _run


def _limit_resources(limit_bytes: int, cpu_seconds: int) -> Callable[[], None]:
    def _apply() -> None:
        try:
            import resource

            if limit_bytes > 0:
                resource.setrlimit(resource.RLIMIT_DATA, (limit_bytes, limit_bytes))
            if cpu_seconds > 0:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 60))
        except Exception:
            pass

    return _apply


def _install_command(module: str) -> list[str]:
    if shutil.which("uv"):
        return ["uv", "pip", "install", "--python", sys.executable, module]
    return [sys.executable, "-m", "pip", "install", module]


def _pip_install(module: str, *, timeout_sec: int, env: dict[str, str] | None) -> tuple[bool, str]:
    try:
        proc = subprocess.run(_install_command(module), capture_output=True, text=True, timeout=timeout_sec, env=env)
        return proc.returncode == 0, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    except subprocess.TimeoutExpired as exc:
        out = ""
        if isinstance(exc.stdout, str):
            out += exc.stdout
        if isinstance(exc.stderr, str):
            out += "\n" + exc.stderr
        return False, out.strip() + "\n(error: uv pip install timed out)"


def write_solution_py(workspace: Path, source: str, filename: str = "solution.py") -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / filename
    path.write_text(source, encoding="utf-8")
    return path


def combine_stdout_stderr(stdout: str, stderr: str) -> str:
    parts: list[str] = []
    if stdout.strip():
        parts.append("--- stdout ---\n" + stdout.rstrip())
    if stderr.strip():
        parts.append("--- stderr ---\n" + stderr.rstrip())
    if not parts:
        return "(no output)"
    return "\n\n".join(parts)


def truncate_output(
    text: str,
    *,
    line_threshold: int = TRUNCATE_LINE_THRESHOLD,
    head_lines: int = TRUNCATE_HEAD_LINES,
    tail_lines: int = TRUNCATE_TAIL_LINES,
    max_chars: int = MAX_OUTPUT_CHARS,
) -> str:
    if not text:
        return text
    out = text
    lines = out.splitlines()
    if len(lines) > line_threshold:
        omitted = len(lines) - head_lines - tail_lines
        out = (
            "\n".join(lines[:head_lines])
            + f"\n\n... ({omitted} lines omitted) ...\n\n"
            + "\n".join(lines[-tail_lines:])
        )
    if len(out) > max_chars:
        half = max_chars // 2
        out = out[:half] + "\n\n... [truncated by character limit] ...\n\n" + out[-half:]
    return out


def _failure(script_path: Path, message: str) -> ExecutionResult:
    return ExecutionResult(-1, "", "", message, False, script_path)


def run_solution(
    workspace: Path,
    *,
    timeout_sec: int,
    env: dict[str, str] | None = None,
    sandbox: bool = True,
    script: str = "solution.py",
    auto_install_max_attempts: int = AUTO_INSTALL_MAX_ATTEMPTS,
    auto_install_timeout_sec: int = AUTO_INSTALL_TIMEOUT_SEC,
) -> ExecutionResult:
    script_path = workspace / script
    if not script_path.is_file():
        return _failure(script_path, f"error: script not found: {script_path}")
    run_env = env
    box = solution_sandbox_for(workspace) if sandbox else None
    if box is not None:
        if landlock_abi() < 1:
            return _failure(script_path, sandbox_unavailable_message())
        run_env = box.env(run_env)
    mem_cap = SOLUTION_MEMORY_LIMIT_GIB * 1024**3
    cpu_budget = max(0, int(timeout_sec))
    wall = int(cpu_budget * SOLUTION_WALL_CLOCK_MULTIPLIER) or None
    attempts_left = max(0, auto_install_max_attempts)
    while True:
        try:
            proc = subprocess.run(
                [sys.executable, script],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=wall,
                env=run_env,
                preexec_fn=_chain_preexec(
                    _limit_resources(mem_cap, cpu_budget),
                    box.preexec() if box is not None else None,
                ),
            )
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            partial = combine_stdout_stderr(out, err) + (
                "\n\n=== RUN ABORTED: WALL-CLOCK BACKSTOP ==="
                f"\n(error: the process ran {int(timeout_sec * SOLUTION_WALL_CLOCK_MULTIPLIER)}s"
                " of ELAPSED time without exhausting its CPU budget, so it was killed and no"
                " submission.csv was produced. Compute time is bounded separately, so hitting"
                " this limit means the process spent its time waiting rather than working --"
                " typically a network call with no timeout, a lock, or a deadlock."
                "\nCheck for blocking IO, set timeouts on any download or request, and do not"
                " wait on something that may never arrive.)"
            )
            return ExecutionResult(-124, out, err, truncate_output(partial), True, script_path)
        except subprocess.SubprocessError as exc:
            return _failure(script_path, f"error: could not start solution.py inside the filesystem sandbox: {exc}")
        except OSError as exc:
            return _failure(script_path, f"error: failed to run subprocess: {exc}")
        combined = combine_stdout_stderr(proc.stdout or "", proc.stderr or "")
        combined += _memory_announcement(proc.returncode, combined, mem_cap)
        combined += _cpu_budget_announcement(proc.returncode, cpu_budget)
        result = ExecutionResult(
            proc.returncode, proc.stdout or "", proc.stderr or "", truncate_output(combined), False, script_path
        )
        if attempts_left > 0 and result.returncode != 0:
            missing = _extract_missing_module_name(stderr=result.stderr, stdout=result.stdout)
            if missing and _DISTRIBUTION_NAME.fullmatch(missing):
                ok, install_log = _pip_install(missing, timeout_sec=auto_install_timeout_sec, env=run_env)
                if ok:
                    attempts_left -= 1
                    continue
                hint = f"\n\n(auto-install) failed to install {missing!r}:\n{install_log[-1200:]}"
                return ExecutionResult(
                    result.returncode, result.stdout, result.stderr,
                    (result.output_text or "") + hint, result.timed_out, script_path,
                )
        return result
