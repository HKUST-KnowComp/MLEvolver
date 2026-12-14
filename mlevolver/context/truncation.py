from mlevolver.history import Attempt, render_attempts_full
from mlevolver.tokens import count_tokens


def select_recent_attempts(
    history: list[Attempt],
    *,
    budget_tokens: int | None = None,
    include_code: bool = True,
    all_attempts: list[Attempt] | None = None,
    is_lower_better: bool = False,
) -> list[Attempt]:
    if not history:
        return []
    selected = list(history)
    if budget_tokens is None:
        return selected
    budget = max(0, int(budget_tokens))

    def _fits(start: int) -> bool:
        text = render_attempts_full(
            selected[start:], include_code=include_code,
            all_attempts=all_attempts, is_lower_better=is_lower_better,
        )
        return count_tokens(text) <= budget

    if len(selected) <= 1 or _fits(0):
        return selected
    lo, hi = 1, len(selected) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _fits(mid):
            hi = mid
        else:
            lo = mid + 1
    return selected[lo:]


def build_recent_attempts_full(
    history: list[Attempt],
    *,
    budget_tokens: int | None = None,
    include_code: bool = True,
    is_lower_better: bool = False,
) -> str:
    if not history:
        return "(no prior attempts yet)"
    labelled = history if not include_code else None
    return render_attempts_full(
        select_recent_attempts(
            history, budget_tokens=budget_tokens, include_code=include_code,
            all_attempts=labelled, is_lower_better=is_lower_better,
        ),
        include_code=include_code,
        all_attempts=labelled,
        is_lower_better=is_lower_better,
    )
