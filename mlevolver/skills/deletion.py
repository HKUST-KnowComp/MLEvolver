from typing import Any

from mlevolver.recorder import append_jsonl, utc_now
from mlevolver.skills.library import DELETED, STANDING_RULE_TIER, SkillLibrary

DELETIONS_FILE = "deletions.jsonl"


def delete_unused_skills(library: SkillLibrary, *, global_iter: int, deletion_threshold: int) -> list[dict[str, Any]]:
    if deletion_threshold <= 0:
        return []
    skills = library.load_usage()["skills"]
    deleted: list[dict[str, Any]] = []
    for entry in library.active():
        entry_id = str(entry.get("entry_id", "")).strip()
        if not entry_id or entry.get("tier") == STANDING_RULE_TIER:
            continue
        record = skills.get(entry_id)
        if record is None or record["unused_streak"] < deletion_threshold:
            continue
        library.set_status(entry_id, DELETED)
        row = {
            "timestamp_utc": utc_now(),
            "iteration": global_iter,
            "entry_id": entry_id,
            "reason": "unused_streak",
            "detail": (
                f"unused_streak={record['unused_streak']} age={global_iter - record['created_at']} "
                f"deletion_threshold={deletion_threshold}"
            ),
        }
        append_jsonl(library.directory / DELETIONS_FILE, row)
        deleted.append(row)
    return deleted


def run_deletion_pass(
    library: SkillLibrary,
    *,
    global_iter: int,
    selected_ids: list[str],
    deletion_threshold: int,
) -> list[dict[str, Any]]:
    library.record_usage(selected_ids, global_iter=global_iter)
    return delete_unused_skills(library, global_iter=global_iter, deletion_threshold=deletion_threshold)
