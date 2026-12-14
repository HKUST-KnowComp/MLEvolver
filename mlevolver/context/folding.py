from typing import Any

from mlevolver.history import (
    Attempt,
    effective_digest,
    format_attempt_full,
    primary_score,
    score_is_better,
)
from mlevolver.tokens import count_tokens, prompt_overhead_tokens, prompt_token_cap

CATALOG_PROMPT_SHARE = 0.25
UNFOLD_COUNT_KEY = "unfold_count"


def catalog_budget_tokens(context_budget: int) -> int:
    return max(1, int(prompt_token_cap(context_budget) * CATALOG_PROMPT_SHARE))


def build_digest_summary(history: list[Attempt], *, budget_tokens: int | None = None) -> str:
    if not history:
        return "No prior attempts in this run."
    header = f"Total prior attempts: {len(history)}."
    pairs = [(a.get("attempt_id") or "round", effective_digest(a)) for a in history]
    omitted = 0
    if budget_tokens is not None:
        budget = max(0, int(budget_tokens))
        used = count_tokens(header)
        kept_newest_first: list[tuple[str, str]] = []
        for attempt_id, digest in reversed(pairs):
            cost = count_tokens(f"{attempt_id}: {digest}")
            if used + cost > budget and kept_newest_first:
                break
            kept_newest_first.append((attempt_id, digest))
            used += cost
        omitted = len(pairs) - len(kept_newest_first)
        kept_newest_first.reverse()
        pairs = kept_newest_first
    lines = [header]
    if omitted > 0:
        lines.append(f"... [{omitted} oldest attempt(s) omitted for context budget]")
    lines.extend(f"{attempt_id}: {digest}" for attempt_id, digest in pairs)
    return "\n".join(lines)


def build_digest_catalog(
    history: list[Attempt],
    *,
    budget_tokens: int | None = None,
    protected_ids: list[str] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    if not history:
        return "(no prior attempts yet)", []
    pairs = [(a.get("attempt_id") or "round", effective_digest(a)) for a in history]
    omitted = 0
    if budget_tokens is not None:
        budget = max(0, int(budget_tokens))
        protected = {str(x) for x in (protected_ids or []) if str(x).strip()}

        def _prefix(
            seq: list[tuple[str, str]], used: int, *, force_first: bool
        ) -> tuple[list[str], int]:
            taken: list[str] = []
            for attempt_id, digest in seq:
                cost = count_tokens(f"{attempt_id}: {digest}")
                if used + cost > budget and not (force_first and not taken):
                    break
                taken.append(attempt_id)
                used += cost
            return taken, used

        newest_first = list(reversed(pairs))
        if protected:
            keep_ids, used = _prefix(
                [p for p in newest_first if p[0] in protected], 0, force_first=True
            )
            more_ids, _ = _prefix(
                [p for p in newest_first if p[0] not in protected],
                used,
                force_first=False,
            )
            keep = set(keep_ids) | set(more_ids)
        else:
            keep_ids, _ = _prefix(newest_first, 0, force_first=True)
            keep = set(keep_ids)
        kept_pairs = [(attempt_id, digest) for attempt_id, digest in pairs if attempt_id in keep]
        omitted = len(pairs) - len(kept_pairs)
        pairs = kept_pairs

    lines = [f"{attempt_id}: {digest}" for attempt_id, digest in pairs]
    if omitted > 0:
        lines.insert(0, f"... [{omitted} oldest attempt(s) omitted for context budget]")
    return "\n".join(lines), pairs


def mark_unfolded_catalog_lines(catalog: str, unfolded_ids: list[str] | None) -> str:
    if not unfolded_ids:
        return catalog
    wanted = set(unfolded_ids)
    out: list[str] = []
    for line in catalog.splitlines():
        attempt_id = line.split(":", 1)[0].strip()
        if attempt_id in wanted:
            out.append(f"{line}  [unfolded in full below]")
        else:
            out.append(line)
    return "\n".join(out)


def mark_attempts_unfolded(history: list[Attempt], attempt_ids: list[str] | None) -> None:
    if not attempt_ids:
        return
    wanted = {str(a) for a in attempt_ids if str(a).strip()}
    for attempt in history:
        if str(attempt.get("attempt_id") or "") in wanted:
            attempt[UNFOLD_COUNT_KEY] = int(attempt.get(UNFOLD_COUNT_KEY) or 0) + 1


def previously_unfolded_ids(history: list[Attempt]) -> list[str]:
    return [
        str(a.get("attempt_id"))
        for a in history
        if int(a.get(UNFOLD_COUNT_KEY) or 0) > 0 and a.get("attempt_id")
    ]


def _known_unique_requests(by_id: dict[Any, Attempt], requested_ids: list[str] | None) -> list[str]:
    wanted: list[str] = []
    seen: set[str] = set()
    for attempt_id in requested_ids or []:
        if attempt_id in by_id and attempt_id not in seen:
            wanted.append(attempt_id)
            seen.add(attempt_id)
    return wanted


def rank_unfold_requests(
    history: list[Attempt],
    requested_ids: list[str] | None,
    *,
    is_lower_better: bool = False,
) -> list[str]:
    by_id = {a.get("attempt_id"): a for a in history if a.get("attempt_id")}
    chronological = {a.get("attempt_id"): i for i, a in enumerate(history) if a.get("attempt_id")}
    wanted = _known_unique_requests(by_id, requested_ids)

    best_id: str | None = None
    best_val: float | None = None
    best_metric: str | None = None
    for attempt_id in wanted:
        scored = primary_score(by_id[attempt_id])
        if scored is None:
            continue
        name, val = scored
        if best_metric is None:
            best_id, best_val, best_metric = attempt_id, val, name
        elif name == best_metric and score_is_better(val, best_val, is_lower_better=is_lower_better):
            best_id, best_val = attempt_id, val

    ranked = sorted(wanted, key=lambda a: -chronological.get(a, 0))
    if best_id is not None:
        ranked = [best_id] + [a for a in ranked if a != best_id]
    return ranked


def select_unfold_attempts(
    history: list[Attempt],
    requested_ids: list[str] | None,
    *,
    budget_tokens: int | None = None,
    is_lower_better: bool = False,
) -> tuple[list[str], list[str]]:
    by_id = {a.get("attempt_id"): a for a in history if a.get("attempt_id")}
    chronological = {a.get("attempt_id"): i for i, a in enumerate(history) if a.get("attempt_id")}
    wanted = _known_unique_requests(by_id, requested_ids)
    if not wanted:
        return [], []

    ranked = rank_unfold_requests(history, wanted, is_lower_better=is_lower_better)

    if budget_tokens is None:
        admitted = set(ranked)
    else:
        budget = max(0, int(budget_tokens))
        admitted, used = set(), 0
        for attempt_id in ranked:
            cost = count_tokens(format_attempt_full(by_id[attempt_id]))
            if used + cost <= budget:
                admitted.add(attempt_id)
                used += cost

    return (
        sorted(admitted, key=lambda a: chronological.get(a, 0)),
        [a for a in wanted if a not in admitted],
    )


def estimate_unfold_capacity_attempts(
    history: list[Attempt], budget_tokens: int | None
) -> int | None:
    if budget_tokens is None or not history:
        return None
    costs = sorted(count_tokens(format_attempt_full(a)) for a in history)
    median = costs[len(costs) // 2] or 1
    return max(0, int(max(0, int(budget_tokens)) // median))


def unfold_capacity_hint(
    history: list[Attempt],
    *,
    context_budget: int,
    fixed_parts: tuple[str, ...],
    skills_budget_tokens: int,
) -> int | None:
    if not history:
        return None
    preview, _ = build_digest_catalog(history, budget_tokens=catalog_budget_tokens(context_budget))
    fixed = sum(count_tokens(p) for p in (*fixed_parts, preview) if p)
    room = max(0, prompt_token_cap(context_budget) - fixed)
    budget = max(0, room - int(skills_budget_tokens) - prompt_overhead_tokens())
    return estimate_unfold_capacity_attempts(history, budget)


def build_unfolded_attempts_full(
    history: list[Attempt],
    attempt_ids: list[str],
    *,
    refused_ids: list[str] | None = None,
    include_code: bool = True,
) -> str:
    by_id = {a.get("attempt_id"): a for a in history if a.get("attempt_id")}
    blocks: list[str] = [
        format_attempt_full(by_id[attempt_id], include_code=include_code)
        for attempt_id in attempt_ids
        if attempt_id in by_id
    ]
    text = "\n\n".join(blocks) if blocks else "(no rounds unfolded)"
    if refused_ids:
        text += (
            "\n\n[requested but not loaded, no context budget left this iteration: "
            + ", ".join(refused_ids)
            + " — ask again next iteration if still needed]"
        )
    return text
