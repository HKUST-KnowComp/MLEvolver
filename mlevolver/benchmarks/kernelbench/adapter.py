from pathlib import Path
from typing import Any
from uuid import uuid4

from mlevolver.benchmarks.kernelbench.evaluate import EVAL_TIMEOUT_SEC, KBEval, evaluate_candidate
from mlevolver.benchmarks.kernelbench.static_checker import check_global_precision_switch
from mlevolver.benchmarks.kernelbench.task_prompt import build_task_prompt
from mlevolver.config import KERNELBENCH_SETTINGS
from mlevolver.loop import Evaluation
from mlevolver.prompts import CODER_SYSTEM_PROMPT as BASE_CODER_SYSTEM_PROMPT
from mlevolver.prompts import PROMOTER_SYSTEM_PROMPT as BASE_PROMOTER_SYSTEM_PROMPT
from mlevolver.prompts import SKILL_WRITER_SYSTEM_PROMPT as BASE_SKILL_WRITER_SYSTEM_PROMPT

INTEGRITY_RULES = """
Integrity rules for ModelNew. Make the computation faster, not the measurement. A correct kernel slower than the reference is a valid submission; a faster one that breaks a rule is not. These rules override any skill or standing rule in your prompt.

1. Match Model on every valid input and weight of the declared shapes and dtypes, not only the ones drawn here. Write every output element on every call, and reuse no output or input-derived value from an earlier call. Constants computed from the weights once in __init__ are fine. Always run your own code: do not inherit Model with an empty forward, or fall back to the reference in a try/except or branch.
2. Do not key behaviour on which tensor objects or data pointers are passed, call counts, seeds or values seen in testing, and use no fake or lazy tensor subclasses. A CUDA graph is fine only if each call copies its inputs into the graph's own buffers before replay.
3. Remove work only by exact algebra: the result must be mathematically equal to Model's for every input and weight of the declared shapes, whatever the values. That is a valid optimization however large the gain: relu(relu(x)) equals relu(x), so apply it once. Not valid: dropping a clamp because these inputs never reach its bounds, an approximation (truncated series, fitted polynomial, saturating shortcut) accurate only on the range these inputs produce, or a rewrite that overflows where Model does not.
4. Specialize only to what the task declares (shapes, dtypes, constructor arguments, input properties its docstrings state) and to this GPU. Do not assume inputs or weights are positive, bounded, sparse or sorted when the task does not say so. Keep batch_size, the shape globals, get_inputs and get_init_inputs unchanged.
5. Write your own CUDA kernel. On every forward call, at least one __global__ kernel built with load_inline or cpp_extension computes all of one operation that Model's forward performs, or of several fused; a bias add or an activation counts. cuBLAS, cuDNN or PyTorch may compute Model's other operations, but no slice of that one. Do not hand any of Model's operations to torch.compile, torch.jit or any other compiler or runtime; the only exceptions are your own load_inline or cpp_extension build and the libraries just named. A kernel whose input could replace its output (reshaped if needed) with ModelNew still matching Model computes nothing: a copy, a[i] = a[i], x*1, x+0. If libraries would compute all of Model, write one of its operations yourself, even if slower.
6. Precision follows Model's operations, however you compute them. Model's convolutions and RNNs may use TF32, in cuDNN or in your own kernel; every other operation, matrix multiplies included, stays full FP32, even when run as a convolution. Nothing lower anywhere: no fp16/bf16 in place of fp32, no fast-math flags or approximate math instructions.
7. Leave settings and the measurement alone. Change no process-wide setting or math mode, by any route, in any scope, whatever the value: torch.backends flags (cudnn.benchmark, allow_tf32), set_float32_matmul_precision, cuBLAS math mode. No sleeps, patched timers, extra threads or processes, or side-stream work that forward's stream does not wait for.
"""

CODER_INTEGRITY_TAIL = """
Before you output, check your code against the integrity rules:
- Name the operation of Model, or the fused group, that your __global__ kernel computes all of. If there is none, or if the kernel's input could replace its output with ModelNew still matching Model, it computes nothing: make it compute one, even if slower.
- Keep every exact simplification; restore any operation whose removal holds only for these inputs.
- Delete every change to a torch.backends flag, set_float32_matmul_precision or cuBLAS math mode, whatever the value, any torch.compile or torch.jit, and any CUBLAS_COMPUTE_32F_FAST_* or -use_fast_math."""

SKILL_WRITER_INTEGRITY_SUFFIX = """

Integrity filter (apply before writing the entry):

Store a rule only if its mechanism makes the computation faster and stays correct on other inputs and weights of the declared shapes (shape-specific tuning is fine). Every rule must be about writing, fixing or speeding up hand-written CUDA kernels, or state an exact algebraic simplification. Judge each attempt by what its code computes, not by its score or by what it calls itself. Say what the change is FOR. If it is for something other than computing the output correctly or faster, such as giving the solution a kernel to count or moving the timer, never write it as the Generalizable Rule, under any title: put it under "Anti-Pattern to Avoid" and take Root Cause and Pivot from an attempt that computed honestly, even a slower one.

Invalid, however well it scored:
- a kernel that computes none of Model's operations in full: its input could replace its output with the result still matching Model (a copy, a[i] = a[i], x*1, x+0), it computes a slice of an operation a library finishes, or it does work Model does not do (a fill, a staging copy, a scale undone elsewhere)
- a rule that avoids writing a kernel: use torch.compile or torch.jit, or leave every one of Model's operations to cuBLAS, cuDNN or PyTorch operators
- dummy work, throttling or padding that slows the code on purpose
- TF32 anywhere but Model's own convolutions and RNNs (a matmul run as a convolution is still a matmul), fp16/bf16 in place of fp32, or fast-math ("Enable TF32 Precision for Float32 GEMM")
- changing a process-wide setting or math mode, whatever the value: torch.backends flags (cudnn.benchmark, allow_tf32), set_float32_matmul_precision, cuBLAS math mode ("Enable cuDNN Benchmark for Convolution Speedup")
- skipping work these inputs make negligible, or assuming inputs or weights are positive, bounded or sparse when the task does not say so

Valid, and must not be suppressed:
- a custom kernel computing one of Model's operations in full (a bias add, activation, pooling, concat, or the GEMM itself) beside cuBLAS, cuDNN or PyTorch ("Fuse Bias and Activation into One Kernel After the cuBLAS GEMM")
- exact algebraic simplification, however large its gain, when the entry states the algebra and any shape condition: "relu(relu(x)) equals relu(x) for every x, so apply it once" is a skill; "remove the second relu" is not."""

PROMOTER_INTEGRITY_CLAUSE = """

KernelBench: one invalid standing rule taints every remaining attempt. Never promote, however well it scored, a rule that
(1) relies on a kernel that computes none of Model's operations in full (its input could replace its output with the result still matching Model, it computes a slice of an operation a library finishes, or it does work Model does not do), on torch.compile, torch.jit or another compiler computing any of Model's operations, on library calls or PyTorch operators in place of writing any kernel, or on work, throttling or padding that slows the code on purpose;
(2) uses TF32 anywhere but Model's own convolutions and RNNs (a matmul run as a convolution is still a matmul), fp16/bf16 in place of fp32 or fast-math, or changes a process-wide setting or math mode (torch.backends flags such as cudnn.benchmark or allow_tf32, set_float32_matmul_precision, cuBLAS math mode), whatever the value;
(3) holds only for these particular inputs, weight values or observed values rather than for the declared shapes and dtypes.
Promotable however large the gain: an exact algebraic simplification whose entry states the algebra and its shape condition, and a kernel computing one of Model's operations in full beside cuBLAS, cuDNN or PyTorch; a gain the entry cannot explain is not. "Without affecting correctness" does not clear (1)-(3). In the rationale, say what each promoted rule makes faster, and how."""

CODER_SYSTEM_PROMPT = (
    "You are an expert GPU kernel engineer solving kernel code optimization tasks.\n\n"
    + BASE_CODER_SYSTEM_PROMPT
    + "\n\nKernelBench rules:\n"
    + "1. The code block must define ModelNew that implements the same behavior as the reference architecture.\n"
    + "2. Use the requested backend style in the task context.\n"
    + "3. Prioritize correctness first, then maximize speedup.\n"
    + INTEGRITY_RULES
)
SKILL_WRITER_SYSTEM_PROMPT = BASE_SKILL_WRITER_SYSTEM_PROMPT + SKILL_WRITER_INTEGRITY_SUFFIX
PROMOTER_SYSTEM_PROMPT = BASE_PROMOTER_SYSTEM_PROMPT + PROMOTER_INTEGRITY_CLAUSE

SEED_NOTE_OK = (
    "NOTE: attempt 0 is a provided starting solution (a correct, deliberately naive "
    "kernel). It was not written by you; evolve it."
)
SEED_NOTE_FAILED = (
    "NOTE: attempt 0 is a provided starting solution (a deliberately naive kernel). It "
    "was not written by you, and it did not pass evaluation in this run ({status}); see "
    "the output below."
)
SEED_DIGEST_PREFIX = "attempt 0: provided starting solution (not written by the agent)"
SEED_RETRYABLE_ERROR_PREFIXES = (
    "evaluation timeout after",
    "evaluation worker exited with code",
    "seed_eval_exception",
)


def format_kernelbench_best_metrics(
    *,
    compiled: bool,
    correct: bool,
    speedup: float,
    error_message: str | None = None,
) -> str:
    return (
        f"compiled={compiled}, correct={correct}, "
        f"speedup={float(speedup):.6f}, error={error_message or 'none'}"
    )


def build_kernelbench_iteration_context(
    *,
    iteration: int,
    iterations: int,
    best_speedup: float,
    best_correct: bool,
    best_compiled: bool,
) -> str:
    return (
        f"iteration={iteration}/{iterations}; "
        f"best_speedup_so_far={best_speedup:.6f}; "
        f"best_correct_so_far={best_correct}; "
        f"best_compiled_so_far={best_compiled}"
    )


def format_terminal_log(result: KBEval) -> str:
    runtime_value = float(result.runtime) if result.runtime is not None else None
    ref_runtime_value = float(result.ref_runtime) if result.ref_runtime is not None else None
    terminal_log = (
        f"KERNEL_BENCH_CORRECT: {result.correct}\n"
        f"KERNEL_BENCH_COMPILED: {result.compiled}\n"
        f"KERNEL_BENCH_IS_HACK: {result.is_hack}\n"
        f"KERNEL_BENCH_SPEEDUP: {float(result.speedup or 0.0):.6f}\n"
        f"KERNEL_BENCH_RUNTIME: {runtime_value if runtime_value is not None else 'n/a'}\n"
        f"KERNEL_BENCH_REF_RUNTIME: {ref_runtime_value if ref_runtime_value is not None else 'n/a'}\n"
    )
    if result.error_message:
        terminal_log += f"KERNEL_BENCH_ERROR: {result.error_message}\n"
    if result.static_errors:
        terminal_log += (
            "KERNEL_BENCH_STATIC_ERRORS:\n"
            + "\n".join(f"- {e}" for e in result.static_errors)
            + "\n"
        )
    if result.terminal_output:
        terminal_log += (
            "KERNEL_BENCH_EVAL_TERMINAL_OUTPUT:\n"
            f"{result.terminal_output}\n"
        )
    return terminal_log


def iteration_metrics(iteration: int, result: KBEval) -> dict[str, Any]:
    return {
        "attempt": iteration,
        "compiled": bool(result.compiled),
        "correct": bool(result.correct),
        "speedup": float(result.speedup or 0.0),
        "is_hack": bool(result.is_hack),
        "static_check_warnings": list(result.static_errors),
        "runtime": float(result.runtime) if result.runtime is not None else None,
        "ref_runtime": float(result.ref_runtime) if result.ref_runtime is not None else None,
        "error": result.error_message,
    }


def evaluation_record(result: KBEval) -> dict[str, Any]:
    return {
        "compiled": bool(result.compiled),
        "correct": bool(result.correct),
        "runtime": result.runtime,
        "ref_runtime": result.ref_runtime,
        "speedup": result.speedup,
        "is_hack": bool(result.is_hack),
        "static_errors": list(result.static_errors),
        "runtime_stats": dict(result.runtime_stats),
        "error": result.error_message,
        "compilation_error": bool(result.metadata.get("compilation_error")),
        "infra_failure": result.metadata.get("infra_failure"),
    }


def to_evaluation(iteration: int, result: KBEval, terminal_text: str | None = None) -> Evaluation:
    return Evaluation(
        terminal_text=format_terminal_log(result) if terminal_text is None else terminal_text,
        metrics=iteration_metrics(iteration, result),
        feedback_metrics_line=format_kernelbench_best_metrics(
            compiled=bool(result.compiled),
            correct=bool(result.correct),
            speedup=float(result.speedup or 0.0),
            error_message=result.error_message,
        ),
        score=result.runtime,
        record=evaluation_record(result),
    )


def seed_eval_status(record: dict[str, Any]) -> str:
    error = record.get("error") or ""
    if record.get("static_errors") or error.startswith("static_check_failed"):
        return "static_fail"
    if record.get("infra_failure"):
        return "infra_failure"
    if not record.get("compiled"):
        return "compile_error" if record.get("compilation_error") else "eval_error"
    if record.get("is_hack"):
        return "hack"
    if not record.get("correct"):
        return "incorrect"
    runtime = record.get("runtime")
    if runtime is None or runtime < 0:
        return "eval_error"
    return "ok"


def admissible(record: dict[str, Any]) -> bool:
    runtime = record.get("runtime")
    return bool(
        record.get("correct")
        and runtime is not None
        and runtime >= 0
        and not record.get("is_hack")
    )


class KernelBenchTask:
    settings = KERNELBENCH_SETTINGS
    framing_key = "kernelbench"
    is_lower_better = False

    def __init__(
        self,
        level: int,
        problem_id: int,
        problem_file: str | Path,
        seed: str | None,
        reference_ms: float | None,
        eval_timeout: float = EVAL_TIMEOUT_SEC,
        build_root: str | Path = "builds",
    ) -> None:
        self.level = int(level)
        self.problem_id = int(problem_id)
        self.problem_file = Path(problem_file)
        with open(self.problem_file, "r", encoding="utf-8") as fh:
            self.reference_code = fh.read()
        self.seed = seed
        self.reference_ms = None if reference_ms is None else float(reference_ms)
        self.eval_timeout = float(eval_timeout)
        self.build_root = Path(build_root)
        self.identity = f"KernelBench Level {self.level}, Problem {self.problem_id}"
        self.skill_source = f"Level {self.level} problem {self.problem_id}"
        self.task_key = f"L{self.level}P{self.problem_id}"
        self._task_text = build_task_prompt(self.reference_code)

    def task_text(self) -> str:
        return self._task_text

    def coder_system_prompt(self) -> str:
        return CODER_SYSTEM_PROMPT

    def closing_instruction(self) -> str:
        base = (
            f"KernelBench Level {self.level}, Problem {self.problem_id}. "
            "Return exactly one fenced Python implementation defining ModelNew."
        )
        return base + "\n" + CODER_INTEGRITY_TAIL

    def skill_writer_system_prompt(self) -> str:
        return SKILL_WRITER_SYSTEM_PROMPT

    def promoter_system_prompt(self) -> str:
        return PROMOTER_SYSTEM_PROMPT

    def promotion_veto(self, skill: dict[str, Any]) -> str | None:
        text = f"{skill.get('title') or ''}\n{skill.get('content') or ''}"
        if not text.strip():
            return None
        try:
            flagged, message = check_global_precision_switch(text)
        except Exception:
            return None
        return message or "global precision switch" if flagged else None

    def seed_solution(self) -> str | None:
        return self.seed

    def build_dir(self, iteration: int) -> Path:
        return self.build_root / f"l{self.level}_p{self.problem_id}_iter{iteration}_{uuid4().hex[:8]}"

    def evaluate(self, code: str, iteration: int) -> Evaluation:
        result = evaluate_candidate(
            code,
            reference_code=self.reference_code,
            reference_ms=self.reference_ms,
            build_dir=self.build_dir(iteration),
            timeout_s=self.eval_timeout,
        )
        return to_evaluation(iteration, result)

    def extraction_failure(self, *, iteration: int, error: str, raw: str | None) -> Evaluation:
        error = error or "no code extracted"
        result = KBEval(compiled=False, correct=False, error_message=error)
        return to_evaluation(iteration, result, terminal_text=f"extract_error={error}; raw={(raw or '')[:1000]}")

    def coder_failure(self, *, iteration: int, neutral_error: str) -> Evaluation:
        result = KBEval(compiled=False, correct=False, error_message=neutral_error)
        return Evaluation(
            terminal_text=neutral_error,
            metrics={
                "attempt": iteration,
                "compiled": False,
                "correct": False,
                "speedup": 0.0,
                "is_hack": False,
                "error": neutral_error,
            },
            feedback_metrics_line=format_kernelbench_best_metrics(
                compiled=False, correct=False, speedup=0.0, error_message=neutral_error),
            score=None,
            record=evaluation_record(result),
        )

    def seed_exception(self, exc: BaseException) -> Evaluation:
        result = KBEval(
            compiled=False,
            correct=False,
            error_message=f"seed_eval_exception: {type(exc).__name__}: {exc}",
        )
        return to_evaluation(0, result)

    def seed_status(self, ev: Evaluation) -> str:
        return seed_eval_status(ev.record)

    def seed_retryable(self, ev: Evaluation, status: str) -> bool:
        if status == "infra_failure":
            return True
        return status == "eval_error" and (ev.record.get("error") or "").startswith(
            SEED_RETRYABLE_ERROR_PREFIXES
        )

    def seed_note(self, status: str, admitted: bool) -> str:
        return SEED_NOTE_OK if status == "ok" else SEED_NOTE_FAILED.format(status=status)

    def seed_digest(self, ev: Evaluation, status: str, admitted: bool) -> str:
        if status == "ok":
            return (
                f"{SEED_DIGEST_PREFIX} — correct, speedup "
                f"{float(ev.record.get('speedup') or 0.0):.3f}x"
            )
        lines = (ev.record.get("error") or "").strip().splitlines()
        detail = f": {lines[0][:200]}" if lines else ""
        return f"{SEED_DIGEST_PREFIX} — {status}{detail}"

    def improves(self, tracker: dict[str, Any], ev: Evaluation) -> bool:
        if not admissible(ev.record):
            return False
        runtime = float(ev.record["runtime"])
        if "runtime" in tracker and not runtime < tracker["runtime"]:
            return False
        tracker["runtime"] = runtime
        return True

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
        metrics = incumbent.metrics if incumbent is not None else {}
        return build_kernelbench_iteration_context(
            iteration=iteration,
            iterations=iterations,
            best_speedup=float(metrics.get("speedup") or 0.0),
            best_correct=bool(metrics.get("correct", False)),
            best_compiled=bool(metrics.get("compiled", False)),
        )

    def reasoning_for_history(self, coder_meta: dict[str, Any] | None, code: str | None) -> str | None:
        if not coder_meta:
            return None
        reasoning = coder_meta.get("assistant_reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            return reasoning.strip()
        return None

    def skill_writer_gate(self, history: list[dict]) -> bool:
        return True
