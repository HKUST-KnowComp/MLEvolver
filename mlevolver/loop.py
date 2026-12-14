import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mlevolver.config import CONTEXT_BUDGET, AgentConfig, BenchmarkSettings
from mlevolver.context.compaction import abnormal_skip_reason, build_compaction_block, run_compaction
from mlevolver.history import (
    BEST_EVAL_FEEDBACK_EMPTY,
    MODEL_CALL_FAILURE_NOTE,
    Attempt,
    finalize_attempt,
    format_best_eval_feedback,
    set_digest,
)
from mlevolver.llm import LLMUnavailableError, is_timeout_error
from mlevolver.parsing import extract_python_code, get_fallback_action
from mlevolver.recorder import Recorder, code_sha256
from mlevolver.skills.library import SkillLibrary
from mlevolver.skills.writer import write_skills
from mlevolver.steps import DigestError, prompt_budget, record_turn, run_turn, skill_ids, summarize_attempt

SEED_EVAL_MAX_ATTEMPTS = 3
SEED_RETRY_SLEEP_SEC = 60.0
SEED_ATTEMPT_ID = "round_0"
SEED_ACTION = "seed"

HISTORY_FILE = "history.json"
RESULT_FILE = "result.json"
SEED_FILE = "seed.json"
SEED_SOLUTION_FILE = "seed_solution.py"
BEST_SOLUTION_FILE = "best_solution.py"


@dataclass
class Evaluation:
    terminal_text: str
    metrics: dict[str, Any]
    feedback_metrics_line: str
    score: float | None = None
    rank: int | None = None
    record: dict[str, Any] = field(default_factory=dict)


class Benchmark(Protocol):
    settings: BenchmarkSettings
    identity: str
    framing_key: str
    skill_source: str
    task_key: str
    is_lower_better: bool

    def task_text(self) -> str: ...

    def coder_system_prompt(self) -> str: ...

    def closing_instruction(self) -> str: ...

    def skill_writer_system_prompt(self) -> str: ...

    def promoter_system_prompt(self) -> str: ...

    def promotion_veto(self, skill: dict[str, Any]) -> str | None: ...

    def seed_solution(self) -> str | None: ...

    def evaluate(self, code: str, iteration: int) -> Evaluation: ...

    def extraction_failure(self, *, iteration: int, error: str, raw: str | None) -> Evaluation: ...

    def coder_failure(self, *, iteration: int, neutral_error: str) -> Evaluation: ...

    def seed_exception(self, exc: BaseException) -> Evaluation: ...

    def seed_status(self, ev: Evaluation) -> str: ...

    def seed_retryable(self, ev: Evaluation, status: str) -> bool: ...

    def seed_note(self, status: str, admitted: bool) -> str: ...

    def seed_digest(self, ev: Evaluation, status: str, admitted: bool) -> str: ...

    def improves(self, tracker: dict[str, Any], ev: Evaluation) -> bool: ...

    def iteration_context(
        self,
        *,
        iteration: int,
        iterations: int,
        history: list[dict],
        incumbent: Evaluation | None,
        incumbent_attempt: dict | None,
        seeded: bool,
    ) -> str: ...

    def reasoning_for_history(self, coder_meta: dict[str, Any] | None, code: str | None) -> str | None: ...

    def skill_writer_gate(self, history: list[dict]) -> bool: ...


@dataclass
class TaskResult:
    task_key: str
    status: str
    error: str | None
    iterations_run: int
    best_iteration: int | None
    best_record: dict[str, Any] | None
    seed: dict[str, Any] | None


def fallback_action(iteration: int, evaluated_correct: list[bool], history: list[Attempt], seeded: bool) -> str:
    has_prior = bool(history) and seeded
    is_last_correct = bool(evaluated_correct and evaluated_correct[-1])
    if has_prior and not evaluated_correct:
        is_last_correct = bool((history[-1].get("metrics") or {}).get("correct"))
    return get_fallback_action(iteration, evaluated_correct, is_last_correct, has_prior_attempt=has_prior)


def evaluate_seed(benchmark: Benchmark, seed: str) -> tuple[Evaluation, str, int]:
    evaluations = 0
    while True:
        evaluations += 1
        try:
            ev = benchmark.evaluate(seed, 0)
        except Exception as exc:
            ev = benchmark.seed_exception(exc)
        status = benchmark.seed_status(ev)
        if (
            status == "ok"
            or benchmark.improves({}, ev)
            or not benchmark.seed_retryable(ev, status)
            or evaluations >= SEED_EVAL_MAX_ATTEMPTS
        ):
            return ev, status, evaluations
        print(
            f"[seed] {benchmark.task_key}: {status} on seed evaluation {evaluations}/{SEED_EVAL_MAX_ATTEMPTS}; "
            f"retrying in {SEED_RETRY_SLEEP_SEC:.0f}s",
            flush=True,
        )
        time.sleep(SEED_RETRY_SLEEP_SEC)


class _Task:
    def __init__(self, benchmark: Benchmark, config: AgentConfig, llm: Any, out_dir: Path, iterations: int,
                 context_budget: int) -> None:
        self.benchmark = benchmark
        self.settings = benchmark.settings
        self.config = config
        self.llm = llm
        self.out_dir = out_dir
        self.iterations = iterations
        self.context_budget = context_budget
        self.recorder = Recorder(out_dir)
        self.library = SkillLibrary(
            out_dir,
            source=benchmark.skill_source,
            llm=llm,
            merging=config.merging,
            similarity_threshold=config.similarity_threshold,
            merging_max_tokens=self.settings.merging_max_tokens,
            llm_timeout_sec=self.settings.llm_timeout_sec,
            recorder=self.recorder,
        )
        self.history: list[Attempt] = []
        self.best_tracker: dict[str, Any] = {}
        self.incumbent_tracker: dict[str, Any] = {}
        self.incumbent: Evaluation | None = None
        self.incumbent_attempt: Attempt | None = None
        self.best_eval_feedback = BEST_EVAL_FEEDBACK_EMPTY
        self.best_iteration: int | None = None
        self.best_record: dict[str, Any] | None = None
        self.last_written = 0
        self.fatal_errors = 0
        self.prev_total_tokens: int | None = None
        self.evaluated_correct: list[bool] = []
        self.seed = benchmark.seed_solution()
        self.seeded = bool(self.seed and self.seed.strip())
        self.seed_info: dict[str, Any] | None = None
        self.stop_error: str | None = None

    def attempt_id(self, iteration: int) -> str | None:
        return f"round_{iteration}" if self.seeded else None

    def run_seed(self) -> None:
        seed = str(self.seed)
        ev, status, evaluations = evaluate_seed(self.benchmark, seed)
        admitted = self.benchmark.improves(self.incumbent_tracker, ev)
        terminal = self.benchmark.seed_note(status, admitted) + "\n" + ev.terminal_text
        attempt = finalize_attempt(
            self.history,
            iteration=0,
            action=SEED_ACTION,
            code=seed,
            terminal=[terminal],
            metrics={**ev.metrics, "is_seed": True},
            attempt_id=SEED_ATTEMPT_ID,
        )
        set_digest(attempt, self.benchmark.seed_digest(ev, status, admitted))
        if admitted:
            self.incumbent = ev
            self.incumbent_attempt = attempt
            self.best_eval_feedback = format_best_eval_feedback(
                iteration=0,
                metrics_line=ev.feedback_metrics_line,
                evaluation_output=terminal,
                candidate_code=seed,
            )
        self.last_written = max(self.last_written, 1)
        self.seed_info = {
            "status": status,
            "evaluations": evaluations,
            "admitted": admitted,
            "sha256": code_sha256(seed),
            "record": dict(ev.record),
        }
        self.recorder.write_text(SEED_SOLUTION_FILE, seed)
        self.recorder.write_json(SEED_FILE, {**self.seed_info, "terminal": terminal})
        self.recorder.write_json(HISTORY_FILE, self.history)

    def compaction(self, iteration: int) -> tuple[str, dict[str, Any]]:
        if self.config.context != "compaction":
            return "", {}
        out = run_compaction(
            history=self.history,
            directory=self.out_dir,
            iteration=iteration,
            prev_total_tokens=self.prev_total_tokens,
            context_budget=self.context_budget,
            llm=self.llm,
            reasoning_cap=self.settings.compaction_reasoning_cap,
            recorder=self.recorder,
            max_tokens=self.settings.compaction_max_tokens,
            timeout=self.settings.llm_timeout_sec,
        )
        block = build_compaction_block(
            task=self.benchmark.task_text(),
            summary=out["summary"],
            history=self.history,
            last_compacted_iteration=out["state"]["last_compacted_iteration"],
            just_compacted=out["just_compacted"],
            tail=out["tail"],
            reasoning_cap=self.settings.compaction_reasoning_cap,
        )
        metrics: dict[str, Any] = {"compress_did_run": out["compacted"], "compress_reason": out["reason"]}
        skip = abnormal_skip_reason(out)
        if skip:
            metrics["compress_skip_reason"] = skip
        return block, metrics

    def history_metrics(self, ev: Evaluation, compaction_metrics: dict[str, Any]) -> dict[str, Any]:
        if self.settings.compaction_metrics_in_history:
            return {**ev.metrics, **compaction_metrics}
        return dict(ev.metrics)

    def summarize(self, attempt: Attempt, iteration: int) -> None:
        summarize_attempt(
            attempt,
            enable=self.config.context == "folding",
            llm=self.llm,
            max_tokens=self.settings.digest_max_tokens,
            recorder=self.recorder,
            iteration=iteration,
            timeout=self.settings.llm_timeout_sec,
        )

    def record(self, iteration: int, attempt: Attempt, ev: Evaluation, **fields: Any) -> None:
        self.recorder.attempt({
            "iteration": iteration,
            "attempt_id": attempt.get("attempt_id"),
            "action": attempt.get("action"),
            **ev.record,
            **fields,
        })
        self.recorder.write_json(HISTORY_FILE, self.history)

    def coder_failure(self, iteration: int, action: str, exc: BaseException, compaction_metrics: dict[str, Any],
                      marker: str) -> None:
        ev = self.benchmark.coder_failure(iteration=iteration, neutral_error=f"{marker} {MODEL_CALL_FAILURE_NOTE}")
        attempt = finalize_attempt(
            self.history,
            iteration=iteration,
            action=action,
            code=None,
            terminal=[ev.terminal_text],
            metrics=self.history_metrics(ev, compaction_metrics),
            skills_used=[],
            attempt_id=self.attempt_id(iteration),
        )
        self.summarize(attempt, iteration)
        self.record(
            iteration, attempt, ev,
            code=None,
            matches_seed=False,
            is_new_best=False,
            is_new_incumbent=False,
            skills_used=[],
            compaction=compaction_metrics,
            coder_error=f"{type(exc).__name__}: {exc}",
        )

    def iterate(self, iteration: int) -> bool:
        benchmark, settings = self.benchmark, self.settings
        iteration_context = benchmark.iteration_context(
            iteration=iteration,
            iterations=self.iterations,
            history=self.history,
            incumbent=self.incumbent,
            incumbent_attempt=self.incumbent_attempt,
            seeded=self.seeded,
        )
        action = fallback_action(iteration, self.evaluated_correct, self.history, self.seeded)
        compaction_block, compaction_metrics = self.compaction(iteration)
        try:
            turn = run_turn(
                benchmark=benchmark,
                agent=self.config,
                library=self.library,
                llm=self.llm,
                history=self.history,
                iteration=iteration,
                iteration_context=iteration_context,
                best_eval_feedback=self.best_eval_feedback,
                compaction_block=compaction_block,
                context_budget=self.context_budget,
                recorder=self.recorder,
            )
            raw, tokens, meta = self.llm.chat(
                turn.messages, role="coder", max_tokens=settings.coder_max_tokens, timeout=settings.llm_timeout_sec
            )
        except LLMUnavailableError as exc:
            self.coder_failure(iteration, action, exc, compaction_metrics, "endpoint_outage:")
            raise
        except Exception as exc:
            timed_out = is_timeout_error(exc)
            if not timed_out:
                self.fatal_errors += 1
            print(f"[loop] {benchmark.task_key} iteration {iteration}: coder call failed: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            self.coder_failure(iteration, action, exc, compaction_metrics, "coder_call_error:")
            if isinstance(exc, (MemoryError, SystemError)) or (
                not timed_out and self.fatal_errors >= settings.max_fatal_errors
            ):
                self.stop_error = f"coder_call_error: {type(exc).__name__}: {exc}"
                return False
            return True
        meta = dict(meta or {})
        record_turn(
            self.recorder, iteration=iteration, phase="coder", messages=turn.messages, text=raw,
            tokens=tokens, meta=meta, context_budget=self.context_budget,
        )
        code, error = extract_python_code(raw)
        matches_seed = False
        is_new_best = is_new_incumbent = False
        if error or not code:
            code = None
            ev = benchmark.extraction_failure(iteration=iteration, error=error or "no code extracted", raw=raw)
        else:
            ev = benchmark.evaluate(code, iteration)
            matches_seed = self.seeded and code_sha256(code) == code_sha256(self.seed)
            if not matches_seed:
                is_new_best = benchmark.improves(self.best_tracker, ev)
                is_new_incumbent = benchmark.improves(self.incumbent_tracker, ev)
            if is_new_best or is_new_incumbent:
                feedback = format_best_eval_feedback(
                    iteration=iteration,
                    metrics_line=ev.feedback_metrics_line,
                    evaluation_output=ev.terminal_text,
                    candidate_code=code,
                )
                if is_new_incumbent:
                    self.incumbent = ev
                    self.best_eval_feedback = feedback
                if is_new_best:
                    self.best_iteration = iteration
                    self.best_record = dict(ev.record)
                    self.recorder.write_text(BEST_SOLUTION_FILE, code)
        self.evaluated_correct.append(bool(ev.metrics.get("correct")))
        used = skill_ids(turn.selected_skills)
        attempt = finalize_attempt(
            self.history,
            iteration=iteration,
            action=turn.action,
            action_rationale=turn.action_rationale,
            reasoning=benchmark.reasoning_for_history(meta, code),
            code=code,
            terminal=[ev.terminal_text],
            metrics=self.history_metrics(ev, compaction_metrics),
            skills_used=used,
            attempt_id=self.attempt_id(iteration),
        )
        if is_new_incumbent:
            self.incumbent_attempt = attempt
        try:
            self.summarize(attempt, iteration)
            if self.config.context == "compaction":
                total = meta.get("total_tokens_est")
                if total is None:
                    total = meta.get("prompt_tokens_est")
                if total is not None:
                    self.prev_total_tokens = int(total)
            if self.config.promotion and is_new_incumbent and used:
                self.library.record_new_best(used, global_iter=turn.global_iteration)
            if self.config.skills and turn.requested_skills:
                self.last_written = write_skills(
                    self.library,
                    self.history,
                    last_written=self.last_written,
                    topics=turn.requested_skills,
                    llm=self.llm,
                    system_prompt=benchmark.skill_writer_system_prompt(),
                    max_tokens=settings.skill_writer_max_tokens,
                    gate=benchmark.skill_writer_gate if settings.skill_writer_gate else None,
                    is_lower_better=benchmark.is_lower_better,
                    context_budget=self.context_budget,
                    recorder=self.recorder,
                    iteration=iteration,
                    timeout=settings.llm_timeout_sec,
                )
        finally:
            self.record(
                iteration, attempt, ev,
                code=code,
                matches_seed=matches_seed,
                is_new_best=is_new_best,
                is_new_incumbent=is_new_incumbent,
                skills_used=used,
                requested_skills=list(turn.requested_skills),
                unfolded_ids=list(turn.unfolded_ids),
                retrieval=turn.retrieval_events,
                compaction=compaction_metrics,
                coder_prompt=prompt_budget(turn.messages, self.context_budget),
            )
        return True

    def result(self, status: str, error: str | None) -> TaskResult:
        result = TaskResult(
            task_key=self.benchmark.task_key,
            status=status,
            error=error,
            iterations_run=sum(1 for a in self.history if a.get("iteration")),
            best_iteration=self.best_iteration,
            best_record=self.best_record,
            seed=self.seed_info,
        )
        self.recorder.write_json(HISTORY_FILE, self.history)
        self.recorder.write_json(RESULT_FILE, {
            **asdict(result),
            "benchmark": self.settings.name,
            "config": asdict(self.config),
            "iterations": self.iterations,
            "context_budget": self.context_budget,
        })
        return result


def run_task(
    benchmark: Benchmark,
    config: AgentConfig,
    llm: Any,
    out_dir: Path,
    iterations: int,
    *,
    context_budget: int = CONTEXT_BUDGET,
) -> TaskResult:
    task = _Task(benchmark, config, llm, Path(out_dir), int(iterations), int(context_budget))
    try:
        if task.seeded:
            task.run_seed()
        for iteration in range(1, task.iterations + 1):
            if not task.iterate(iteration):
                break
    except LLMUnavailableError as exc:
        task.result("llm_unavailable", f"{type(exc).__name__}: {exc}")
        raise
    except DigestError as exc:
        return task.result("error", f"{type(exc).__name__}: {exc}")
    except Exception:
        return task.result("error", traceback.format_exc())
    if task.stop_error is not None:
        return task.result("error", task.stop_error)
    return task.result("ok", None)
