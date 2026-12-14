from typing import Any


def checkpoints(last: int, every: int) -> list[int]:
    """Include the last recorded attempt, even for short or interrupted runs."""
    if every < 1:
        raise ValueError("every must be positive")
    return [*range(every, last, every), last]


def last_iteration(rows: list[dict[str, Any]]) -> int:
    last = 0
    for row in rows:
        try:
            last = max(last, int(row.get("iteration")))
        except (TypeError, ValueError):
            continue
    return last
