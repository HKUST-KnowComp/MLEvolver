from dataclasses import dataclass
from typing import Any

from mlevolver.context.folding import (
    build_digest_catalog,
    build_digest_summary,
    build_unfolded_attempts_full,
    catalog_budget_tokens,
    mark_attempts_unfolded,
    mark_unfolded_catalog_lines,
    previously_unfolded_ids,
    rank_unfold_requests,
    select_unfold_attempts,
    unfold_capacity_hint,
)
from mlevolver.context.truncation import build_recent_attempts_full, select_recent_attempts
from mlevolver.history import (
    Attempt,
    best_eval_candidate_code,
    format_digest_fallback,
    format_execution_metrics_summary,
    is_model_call_failure_attempt,
    render_attempts_full,
    set_digest,
)
from mlevolver.llm import LLMUnavailableError
from mlevolver.parsing import (
    get_fallback_action,
    parse_action_selector_response,
    parse_attempt_retrieval_response,
    parse_requested_skills,
    parse_skill_picker_response,
)
from mlevolver.prompts import (
    ACTION_SELECTOR_SYSTEM_PROMPT,
    ATTEMPT_RETRIEVAL_SYSTEM_PROMPT,
    BENCHMARK_TASK_FRAMING,
    DIGEST_SYSTEM_PROMPT,
    SKILL_PICKER_SYSTEM_PROMPT,
    build_action_selector_user_message,
    build_attempt_retrieval_user_message,
    build_coder_final_user_appendix,
    build_coder_user_prompt,
    build_digest_user_message,
    build_selected_skills_section,
    build_skill_catalog,
    build_skill_picker_user_message,
    build_task_brief,
    render_selected_skills_section,
    sanitize_task_text,
)
from mlevolver.skills import deletion, promotion
from mlevolver.tokens import (
    SHRINK_MAX_STEPS,
    budget_from_assembled,
    count_prompt_tokens,
    count_tokens,
    prompt_token_cap,
    shrink_block_to_cap,
)

SKILLS_PROMPT_SHARE = 0.25
RETRIEVAL_MAX_TOKENS = 65536
DIGEST_ATTEMPTS = 3
UNFOLDED_NO_SOURCE_HEADING = "\n\n## Unfolded attempts (full record, no source)\n"


@dataclass
class Turn:
    action: str
    action_rationale: str | None
    requested_skills: list[str]
    messages: list[dict[str, str]]
    selected_skills: list[dict[str, Any]]
    unfolded_ids: list[str]
    retrieval_events: list[dict[str, Any]]
    global_iteration: int


class DigestError(RuntimeError):
    pass


def skills_budget_tokens(context_budget: int) -> int:
    return max(1, int(prompt_token_cap(context_budget) * SKILLS_PROMPT_SHARE))


def history_budget_tokens(context_budget: int, fixed_parts: tuple[str, ...]) -> int:
    return max(0, prompt_token_cap(context_budget) - sum(count_tokens(p) for p in fixed_parts if p))


def prompt_budget(messages: list[Any], context_budget: int) -> dict[str, Any]:
    counted = count_prompt_tokens(messages)
    cap = prompt_token_cap(context_budget)
    return {"prompt_tokens_counted": counted, "prompt_token_cap": cap, "over_cap": counted > cap}


def record_turn(
    recorder: Any,
    *,
    iteration: int,
    phase: str,
    messages: list[dict[str, str]],
    text: str | None,
    tokens: int | None,
    meta: dict[str, Any] | None,
    context_budget: int,
    extra: dict[str, Any] | None = None,
) -> None:
    recorder.turn(
        iteration=iteration,
        phase=phase,
        messages=messages,
        text=text,
        meta={
            "completion_tokens_est": tokens,
            **(meta or {}),
            **prompt_budget(messages, context_budget),
            **(extra or {}),
        },
    )


def task_brief_parts(*, identity: str, framing_key: str, task_text: str) -> tuple[str, str, str]:
    brief = build_task_brief(task_text) or BENCHMARK_TASK_FRAMING.get(framing_key, "")
    step_task = "\n\n".join(p for p in (identity, brief) if p) or (
        build_task_brief(task_text) or sanitize_task_text(task_text)
    )
    return step_task, identity, brief


def noncoder_view(settings: Any, context: str, compaction_block: str) -> tuple[str, str]:
    if settings.compaction_coder_only and context == "compaction":
        return "truncation", ""
    return context, compaction_block


def last_attempt_succeeded(history: list[Attempt]) -> bool:
    if not history:
        return False
    metrics = history[-1].get("metrics") or {}
    if metrics.get("extract_ok") is False:
        return False
    if metrics.get("submission_validation_ok") is False:
        return False
    if metrics.get("timed_out"):
        return False
    exit_code = metrics.get("process_exit")
    if exit_code is not None and exit_code != 0:
        return False
    return metrics.get("correct") is True


def previous_attempt_with_code(history: list[Attempt]) -> Attempt | None:
    for attempt in reversed(history):
        if (attempt.get("code") or "").strip():
            return attempt
    return None


def skill_ids(skills: list[dict[str, Any]]) -> list[str]:
    return [str(s.get("entry_id", "")).strip() for s in skills if str(s.get("entry_id", "")).strip()]


def select_action(
    *,
    benchmark: Any,
    llm: Any,
    history: list[Attempt],
    iteration: int,
    task: str,
    context: str,
    compaction_block: str,
    context_budget: int,
    recorder: Any,
) -> tuple[str, str | None, list[str]]:
    settings = benchmark.settings
    view, block = noncoder_view(settings, context, compaction_block)
    folding = view == "folding"
    compacted = view == "compaction" and bool(block.strip())

    def assemble(history_block: str) -> str:
        return build_action_selector_user_message(
            task=task,
            digest_summary=history_block if folding else "",
            recent_attempts="" if (folding or compacted) else history_block,
            context=view,
            compaction_block=block if compacted else "",
        )

    def render(budget: int) -> str:
        if folding:
            return build_digest_summary(history, budget_tokens=budget)
        if compacted:
            return ""
        return build_recent_attempts_full(
            history, budget_tokens=budget, include_code=False, is_lower_better=benchmark.is_lower_better
        )

    def messages_for(history_block: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": ACTION_SELECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": assemble(history_block)},
        ]

    history_block = render(budget_from_assembled(context_budget, assemble, (ACTION_SELECTOR_SYSTEM_PROMPT,)))
    messages = messages_for(history_block)
    if not compacted and history:
        history_block, messages = shrink_block_to_cap(context_budget, history_block, messages_for, render)
    try:
        raw, tokens, meta = llm.chat(
            messages,
            role="action_selector",
            max_tokens=settings.action_selector_max_tokens,
            timeout=settings.llm_timeout_sec,
        )
        record_turn(
            recorder, iteration=iteration, phase="action_selector", messages=messages, text=raw,
            tokens=tokens, meta=meta, context_budget=context_budget,
        )
        action, rationale = parse_action_selector_response(raw)
        requested = parse_requested_skills(raw)
        if action:
            return action, rationale, requested
    except LLMUnavailableError:
        raise
    except Exception:
        pass
    fallback = get_fallback_action(
        iteration, history, last_attempt_succeeded(history), has_prior_attempt=bool(history)
    )
    return fallback, None, []


def picker_attempt_history(
    history: list[Attempt],
    *,
    context: str,
    budget: int,
    context_budget: int,
    is_lower_better: bool,
    unfolded_ids: list[str] | None,
) -> str:
    if not history:
        return ""
    if context == "folding":
        ids = [i for i in (unfolded_ids or []) if i]
        catalog_budget = min(budget, catalog_budget_tokens(context_budget)) if ids else budget
        text = build_digest_summary(history, budget_tokens=catalog_budget)
        while ids:
            section = UNFOLDED_NO_SOURCE_HEADING + build_unfolded_attempts_full(history, ids, include_code=False)
            if count_tokens(text + section) <= budget:
                return text + section
            ids = ids[1:]
        return text
    kept = select_recent_attempts(
        history, budget_tokens=budget, include_code=False, all_attempts=history, is_lower_better=is_lower_better
    )
    return render_attempts_full(kept, include_code=False, all_attempts=history, is_lower_better=is_lower_better)


def pick_skills(
    *,
    benchmark: Any,
    llm: Any,
    library: Any,
    history: list[Attempt],
    iteration: int,
    task: str,
    iteration_context: str,
    best_eval_feedback: str,
    action: str,
    context: str,
    compaction_block: str,
    standing_rules: list[dict[str, Any]],
    unfolded_ids: list[str],
    context_budget: int,
    recorder: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    settings = benchmark.settings
    view, block = noncoder_view(settings, context, compaction_block)
    standing_ids = promotion.standing_rule_ids(standing_rules)
    skills = [s for s in library.active() if str(s.get("entry_id", "")).strip() not in standing_ids]
    if not skills:
        return [], []
    offered = skill_ids(skills)
    catalog = build_skill_catalog(skills)
    titles = promotion.build_standing_titles_block(standing_rules)
    compacted = view == "compaction" and bool(block.strip())
    cap = settings.skill_picker_cap

    def assemble(attempt_history: str) -> str:
        return build_skill_picker_user_message(
            task=task,
            iteration_context=iteration_context,
            best_eval_feedback=best_eval_feedback,
            max_skills=cap,
            skill_catalog=catalog,
            action=action,
            context=view,
            compaction_block=block if compacted else "",
            standing_titles=titles,
            attempt_history=attempt_history,
        )

    def history_at(budget: int) -> str:
        if compacted:
            return ""
        return picker_attempt_history(
            history,
            context=view,
            budget=budget,
            context_budget=context_budget,
            is_lower_better=benchmark.is_lower_better,
            unfolded_ids=unfolded_ids,
        )

    def messages_for(attempt_history: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SKILL_PICKER_SYSTEM_PROMPT},
            {"role": "user", "content": assemble(attempt_history)},
        ]

    attempt_history = history_at(budget_from_assembled(context_budget, assemble, (SKILL_PICKER_SYSTEM_PROMPT,)))
    if attempt_history:
        attempt_history, _ = shrink_block_to_cap(context_budget, attempt_history, messages_for, history_at)
    messages = messages_for(attempt_history)
    try:
        raw, tokens, meta = llm.chat(
            messages,
            role="skill_picker",
            max_tokens=settings.skill_picker_max_tokens,
            timeout=settings.llm_timeout_sec,
        )
        valid_ids = [s.get("entry_id", "") for s in skills if s.get("entry_id")]
        selected_ids = parse_skill_picker_response(raw, valid_ids, cap)
        record_turn(
            recorder, iteration=iteration, phase="skill_picker", messages=messages, text=raw,
            tokens=tokens, meta=meta, context_budget=context_budget,
            extra={"catalog_size": len(skills), "selected_count": len(selected_ids)},
        )
        if selected_ids:
            wanted = set(selected_ids)
            picked = [s for s in skills if s.get("entry_id", "") in wanted]
            return picked[:cap], offered
    except LLMUnavailableError:
        raise
    except Exception:
        pass
    return [], offered


def retrieve_attempts(
    *,
    benchmark: Any,
    llm: Any,
    history: list[Attempt],
    iteration: int,
    action: str,
    action_rationale: str | None,
    task_identity: str,
    task_brief: str,
    budget_attempts: int | None,
    context_budget: int,
    recorder: Any,
) -> tuple[list[str], list[dict[str, Any]]]:
    settings = benchmark.settings
    latest = format_execution_metrics_summary((history[-1] or {}).get("metrics")) or ""
    protected = previously_unfolded_ids(history)

    def user(catalog: str) -> str:
        return build_attempt_retrieval_user_message(
            catalog=catalog,
            action=action,
            task_identity=task_identity,
            task_brief=task_brief,
            action_rationale=action_rationale,
            latest_result=latest,
            budget_attempts=budget_attempts,
        )

    def messages_for(catalog: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": ATTEMPT_RETRIEVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user(catalog)},
        ]

    pairs_by_text: dict[str, list[tuple[str, str]]] = {}

    def catalog_at(budget: int) -> str:
        text, pairs = build_digest_catalog(history, budget_tokens=budget, protected_ids=protected)
        pairs_by_text[text] = pairs
        return text

    catalog = catalog_at(budget_from_assembled(context_budget, user, (ATTEMPT_RETRIEVAL_SYSTEM_PROMPT,)))
    catalog, messages = shrink_block_to_cap(context_budget, catalog, messages_for, catalog_at)
    pairs = pairs_by_text[catalog]
    try:
        raw, tokens, meta = llm.chat(
            messages,
            role="attempt_retrieval",
            max_tokens=min(settings.coder_max_tokens, RETRIEVAL_MAX_TOKENS),
            timeout=settings.llm_timeout_sec,
        )
        record_turn(
            recorder, iteration=iteration, phase="attempt_retrieval", messages=messages, text=raw,
            tokens=tokens, meta=meta, context_budget=context_budget,
        )
        requested, outcome = parse_attempt_retrieval_response(raw, valid_ids={i for i, _ in pairs})
    except Exception as exc:
        return [], [{"outcome": "call_failed", "error": f"{type(exc).__name__}: {exc}"}]
    event = {
        "outcome": outcome,
        "requested": list(requested),
        "catalog_attempts": len(pairs),
        "budget_attempts": budget_attempts,
    }
    return list(dict.fromkeys(requested)), [event]


class CoderPrompt:
    def __init__(
        self,
        *,
        benchmark: Any,
        history: list[Attempt],
        task: str,
        iteration_context: str,
        best_eval_feedback: str,
        action: str,
        selected_skills: list[dict[str, Any]],
        context: str,
        compaction_block: str,
        standing_rules: str,
        unfolded_ids: list[str] | None,
        retrieval_ran: bool,
        context_budget: int,
    ) -> None:
        self.history = history
        self.task = task
        self.iteration_context = iteration_context
        self.best_eval_feedback = best_eval_feedback
        self.action = action
        self.selected_skills = selected_skills
        self.context = context
        self.compacted = context == "compaction" and bool(compaction_block.strip())
        self.folding = context == "folding"
        self.compaction_block = compaction_block if self.compacted else ""
        self.standing_rules = standing_rules
        self.unfolded_ids = list(unfolded_ids or [])
        self.is_lower_better = benchmark.is_lower_better
        self.system = benchmark.coder_system_prompt()
        self.closing = benchmark.closing_instruction()
        self.appendix = build_coder_final_user_appendix(after_retrieval=retrieval_ran)
        self.context_budget = context_budget
        self.cap = prompt_token_cap(context_budget)
        self.skills_budget = skills_budget_tokens(context_budget)
        self.recent: list[Attempt] = []
        self.recent_text = ""
        self.catalog_budget = 0
        self.catalog_unmarked = ""
        self.catalog = ""
        self.admitted: list[str] = []
        self.refused: list[str] = []
        self.unfolded: str | None = None
        if not (self.compacted or self.folding):
            preview = build_selected_skills_section(selected_skills, budget_tokens=self.skills_budget)
            self.recent = select_recent_attempts(
                history,
                budget_tokens=history_budget_tokens(
                    context_budget,
                    (task, preview, iteration_context, best_eval_feedback, self.closing, standing_rules),
                ),
            )
            self.recent_text = render_attempts_full(self.recent)
        self.skills_text, _ = render_selected_skills_section(selected_skills, budget_tokens=self.skills_budget)
        self.previous_code: str | None = None
        self.previous_terminal: str | None = None
        previous = previous_attempt_with_code(history)
        if previous is not None:
            self.previous_code = previous.get("code")
            items = previous.get("terminal") or []
            blob = "\n\n".join(items) if items else ""
            summary = format_execution_metrics_summary(previous.get("metrics"))
            if summary and blob:
                self.previous_terminal = f"{summary}\n{blob}"
            elif summary:
                self.previous_terminal = summary
            elif blob:
                self.previous_terminal = blob
        self.same_as_best = bool(
            self.previous_code and self.previous_code.strip() == best_eval_candidate_code(best_eval_feedback)
        )
        if self.same_as_best:
            self.previous_code = None
            self.previous_terminal = None

    def user(self, recent_text: str | None = None) -> str:
        return build_coder_user_prompt(
            action=self.action,
            history=self.history,
            task=self.task,
            iteration_context=self.iteration_context,
            best_eval_feedback=self.best_eval_feedback,
            recent_attempts=self.recent_text if recent_text is None else recent_text,
            digest_catalog=self.catalog,
            selected_skills=self.skills_text,
            closing_instruction=self.closing,
            standing_rules=self.standing_rules,
            previous_code=self.previous_code,
            previous_terminal=self.previous_terminal,
            previous_code_same_as_best=self.same_as_best,
            unfolded_attempts=self.unfolded,
            context=self.context,
            compaction_block=self.compaction_block,
        )

    def tokens(self, recent_text: str | None = None) -> int:
        return count_prompt_tokens([self.system, self.user(recent_text) + self.appendix])

    def admit_unfolds(self) -> None:
        self.catalog_budget = catalog_budget_tokens(self.context_budget)
        self.catalog_unmarked, _ = build_digest_catalog(self.history, budget_tokens=self.catalog_budget)
        self.catalog = self.catalog_unmarked
        budget = max(0, self.cap - self.tokens(""))
        self.admitted, self.refused = select_unfold_attempts(
            self.history, self.unfolded_ids, budget_tokens=budget, is_lower_better=self.is_lower_better
        )
        if self.admitted or self.refused:
            self.unfolded = build_unfolded_attempts_full(self.history, self.admitted, refused_ids=self.refused)
        self.catalog = mark_unfolded_catalog_lines(self.catalog_unmarked, self.admitted)

    def refit_recent(self) -> None:
        if not self.recent:
            return
        fit = budget_from_assembled(self.context_budget, self.user, (self.system, self.appendix))
        if count_tokens(self.recent_text) > fit:
            self.recent = select_recent_attempts(self.history, budget_tokens=fit)
            self.recent_text = render_attempts_full(self.recent)

    def set_unfolded(self, admitted: list[str], refused: list[str]) -> None:
        self.admitted, self.refused = admitted, refused
        self.unfolded = (
            build_unfolded_attempts_full(self.history, admitted, refused_ids=refused) if (admitted or refused) else None
        )
        self.catalog = mark_unfolded_catalog_lines(self.catalog_unmarked, admitted)

    def shrink(self) -> bool:
        skills_kept = render_selected_skills_section(self.selected_skills, budget_tokens=self.skills_budget)[1]
        counted = self.tokens()
        steps = 0
        past_history = False
        while counted > self.cap:
            steps += 1
            if steps > SHRINK_MAX_STEPS:
                break
            if not self.folding and len(self.recent) > 1:
                self.recent = self.recent[1:]
                self.recent_text = render_attempts_full(self.recent)
            elif self.folding and self.admitted:
                refused = set(self.refused) | {self.admitted[0]}
                self.set_unfolded(
                    self.admitted[1:], list(dict.fromkeys(i for i in self.unfolded_ids if i in refused))
                )
            elif skills_kept > 1:
                skills_kept -= 1
                past_history = True
                self.skills_text, _ = render_selected_skills_section(
                    self.selected_skills, budget_tokens=self.skills_budget, max_skills=skills_kept
                )
            elif self.folding and self.catalog_unmarked.count("\n") > 0:
                step = max(1, counted - self.cap)
                before = self.catalog_unmarked
                base = min(count_tokens(before), self.catalog_budget)
                while True:
                    self.catalog_budget = max(0, base - step)
                    self.catalog_unmarked, _ = build_digest_catalog(self.history, budget_tokens=self.catalog_budget)
                    if self.catalog_unmarked != before or self.catalog_budget <= 0:
                        break
                    step *= 2
                if self.catalog_unmarked == before:
                    break
                past_history = True
                self.catalog = mark_unfolded_catalog_lines(self.catalog_unmarked, self.admitted)
            else:
                break
            counted = self.tokens()
        return counted <= self.cap and not past_history

    def grow(self) -> None:
        if not self.folding:
            pool = select_recent_attempts(self.history)
            while self.recent and len(self.recent) < len(pool):
                trial = pool[len(pool) - len(self.recent) - 1:]
                text = render_attempts_full(trial)
                if self.tokens(text) > self.cap:
                    break
                self.recent, self.recent_text = trial, text
            return
        order = {str(a.get("attempt_id")): i for i, a in enumerate(self.history)}
        for attempt_id in rank_unfold_requests(self.history, self.refused, is_lower_better=self.is_lower_better):
            saved = (self.admitted, self.refused, self.unfolded, self.catalog)
            self.set_unfolded(
                sorted(self.admitted + [attempt_id], key=lambda i: order.get(i, 0)),
                [i for i in self.refused if i != attempt_id],
            )
            if self.tokens() > self.cap:
                self.admitted, self.refused, self.unfolded, self.catalog = saved

    def build(self) -> list[dict[str, str]]:
        if self.folding:
            self.admit_unfolds()
        self.refit_recent()
        if not self.compacted and self.shrink():
            self.grow()
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user() + self.appendix},
        ]


def build_coder_messages(**kwargs: Any) -> list[dict[str, str]]:
    return CoderPrompt(**kwargs).build()


def run_turn(
    *,
    benchmark: Any,
    agent: Any,
    library: Any,
    llm: Any,
    history: list[Attempt],
    iteration: int,
    iteration_context: str,
    best_eval_feedback: str,
    compaction_block: str,
    context_budget: int,
    recorder: Any,
) -> Turn:
    task = benchmark.task_text()
    step_task, identity, brief = task_brief_parts(
        identity=benchmark.identity, framing_key=benchmark.framing_key, task_text=task
    )
    global_iteration = library.bump_iteration()
    standing = promotion.load_standing_rules(library) if agent.promotion else []
    action, rationale, requested = select_action(
        benchmark=benchmark,
        llm=llm,
        history=history,
        iteration=iteration,
        task=step_task,
        context=agent.context,
        compaction_block=compaction_block,
        context_budget=context_budget,
        recorder=recorder,
    )
    if agent.promotion and promotion.request_promotion(
        library,
        benchmark=benchmark,
        llm=llm,
        history=history,
        iteration=iteration,
        task=step_task,
        iteration_context=iteration_context,
        best_eval_feedback=best_eval_feedback,
        standing_rules=standing,
        context=agent.context,
        compaction_block=compaction_block,
        context_budget=context_budget,
        recorder=recorder,
    ):
        standing = promotion.load_standing_rules(library)
    standing_block = promotion.build_standing_rules_block(standing) if standing else ""
    unfolded_ids: list[str] = []
    events: list[dict[str, Any]] = []
    if agent.context == "folding" and history:
        hint = unfold_capacity_hint(
            history,
            context_budget=context_budget,
            fixed_parts=(
                task,
                iteration_context,
                best_eval_feedback,
                benchmark.closing_instruction(),
                standing_block,
                benchmark.coder_system_prompt(),
            ),
            skills_budget_tokens=skills_budget_tokens(context_budget),
        )
        unfolded_ids, events = retrieve_attempts(
            benchmark=benchmark,
            llm=llm,
            history=history,
            iteration=iteration,
            action=action,
            action_rationale=rationale,
            task_identity=identity,
            task_brief=brief,
            budget_attempts=hint,
            context_budget=context_budget,
            recorder=recorder,
        )
        mark_attempts_unfolded(history, unfolded_ids)
    selected: list[dict[str, Any]] = []
    offered: list[str] = []
    if agent.skills:
        selected, offered = pick_skills(
            benchmark=benchmark,
            llm=llm,
            library=library,
            history=history,
            iteration=iteration,
            task=step_task,
            iteration_context=iteration_context,
            best_eval_feedback=best_eval_feedback,
            action=action,
            context=agent.context,
            compaction_block=compaction_block,
            standing_rules=standing,
            unfolded_ids=unfolded_ids,
            context_budget=context_budget,
            recorder=recorder,
        )
    if agent.promotion:
        library.record_offers(offered, global_iter=global_iteration)
        library.record_selections(skill_ids(selected), global_iter=global_iteration)
    deletion.run_deletion_pass(
        library,
        global_iter=global_iteration,
        selected_ids=skill_ids(selected),
        deletion_threshold=agent.deletion_threshold if agent.deletion else 0,
    )
    messages = build_coder_messages(
        benchmark=benchmark,
        history=history,
        task=task,
        iteration_context=iteration_context,
        best_eval_feedback=best_eval_feedback,
        action=action,
        selected_skills=selected,
        context=agent.context,
        compaction_block=compaction_block,
        standing_rules=standing_block,
        unfolded_ids=unfolded_ids,
        retrieval_ran=bool(events),
        context_budget=context_budget,
    )
    return Turn(
        action=action,
        action_rationale=rationale,
        requested_skills=requested,
        messages=messages,
        selected_skills=selected,
        unfolded_ids=unfolded_ids,
        retrieval_events=events,
        global_iteration=global_iteration,
    )


def summarize_attempt(
    attempt: Attempt,
    *,
    enable: bool,
    llm: Any,
    max_tokens: int,
    recorder: Any,
    iteration: int,
    timeout: float,
) -> str:
    fallback = format_digest_fallback(attempt)
    if not enable or is_model_call_failure_attempt(attempt):
        set_digest(attempt, fallback)
        return fallback
    reasoning = attempt.get("reasoning")
    metrics = dict(attempt.get("metrics") or {})
    messages = [
        {"role": "system", "content": DIGEST_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_digest_user_message(
                attempt_id=str(attempt.get("attempt_id") or "round"),
                iteration=int(metrics.get("attempt") or attempt.get("iteration") or 0),
                action=str(attempt.get("action") or "(unknown)"),
                metrics=metrics,
                action_rationale=attempt.get("action_rationale"),
                terminal_excerpt="\n\n".join(attempt.get("terminal") or []).strip() or "(no terminal)",
                code_excerpt=(attempt.get("code") or "").strip() or "(no code)",
                reasoning_excerpt=str(reasoning) if reasoning else None,
            ),
        },
    ]
    last_error = "digest call returned no text"
    for number in range(1, DIGEST_ATTEMPTS + 1):
        try:
            raw, tokens, meta = llm.chat(messages, role="digest", max_tokens=max_tokens, timeout=timeout)
        except LLMUnavailableError:
            raise
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            recorder.turn(
                iteration=iteration, phase="digest", messages=messages, text="",
                meta={"digest_attempt": number, "digest_error": last_error},
            )
            continue
        digest = (raw or "").strip()
        meta = {"completion_tokens_est": tokens, **(meta or {}), "digest_attempt": number}
        if digest:
            set_digest(attempt, digest)
            recorder.turn(iteration=iteration, phase="digest", messages=messages, text=digest, meta=meta)
            return digest
        last_error = "digest call returned empty text"
        recorder.turn(
            iteration=iteration, phase="digest", messages=messages, text="",
            meta={**meta, "digest_error": last_error},
        )
    raise DigestError(
        f"digest failed after {DIGEST_ATTEMPTS} call(s) for {attempt.get('attempt_id') or 'attempt'}: {last_error}"
    )
