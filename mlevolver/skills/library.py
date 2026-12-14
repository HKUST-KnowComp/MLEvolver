import json
import re
from pathlib import Path
from typing import Any

from mlevolver.recorder import append_jsonl, read_jsonl, utc_now, write_json, write_text

SKILLS_FILE = "skills.jsonl"
USAGE_FILE = "skill_usage.json"

ACTIVE = "active"
SUPERSEDED = "superseded"
DELETED = "deleted"

SKILL_TIER = "skill"
STANDING_RULE_TIER = "standing_rule"

TITLE_MAX_CHARS = 120
DESCRIPTION_MAX_CHARS = 1200
PLACEHOLDER_TRIGGER = "No specific trigger provided"

_LABELED_LINE = re.compile(
    r"^\*{0,2}\s*(?P<label>[^:*\n]+?)\s*\*{0,2}\s*:\s*(?P<value>.+?)\s*$",
    re.IGNORECASE,
)


def _parse_labeled_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or ":" not in stripped:
        return None
    match = _LABELED_LINE.match(stripped)
    if match:
        label = match.group("label").strip().casefold().strip("*")
        value = match.group("value").strip().strip("*")
        return label, value
    label_part, _, value_part = stripped.partition(":")
    label = label_part.strip().casefold().lstrip("*").rstrip("*").strip()
    value = value_part.strip().strip("*")
    if label and value:
        return label, value
    return None


def _find_labeled_value(text: str, labels: tuple[str, ...]) -> str | None:
    wanted = {label.casefold() for label in labels}
    for line in text.splitlines():
        parsed = _parse_labeled_line(line)
        if parsed and parsed[0] in wanted:
            return parsed[1].strip()
    return None


def extract_description(text: str) -> str:
    described = _find_labeled_value(text, ("description",))
    if described:
        return described[:DESCRIPTION_MAX_CHARS]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "No description provided"
    return lines[0][:DESCRIPTION_MAX_CHARS]


def extract_title(text: str) -> str:
    titled = _find_labeled_value(text, ("title",))
    if titled:
        return titled[:TITLE_MAX_CHARS]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "Untitled skill"
    described = extract_description(text)
    return (described[:80] + "...") if len(described) > 80 else described


def extract_trigger(text: str) -> str:
    return _find_labeled_value(text, ("applicability trigger", "trigger")) or PLACEHOLDER_TRIGGER


def skill_fields(text: str) -> tuple[str, str, str]:
    return extract_title(text), extract_description(text), extract_trigger(text)


def new_usage_record(entry_id: str, created_at: int) -> dict[str, Any]:
    return {
        "entry_id": entry_id,
        "created_at": created_at,
        "unused_streak": 0,
        "last_selected": None,
        "times_offered": 0,
        "times_selected": 0,
        "promotion_offers": 0,
        "promotion_selections": 0,
        "new_bests": 0,
    }


class SkillLibrary:
    def __init__(
        self,
        directory: Path,
        *,
        source: str,
        llm: Any = None,
        merging: bool = False,
        similarity_threshold: float = 0.8,
        merging_max_tokens: int = 65536,
        llm_timeout_sec: float,
        recorder: Any,
    ) -> None:
        self.directory = Path(directory)
        self.source = source
        self.llm = llm
        self.merging = merging
        self.similarity_threshold = float(similarity_threshold)
        self.merging_max_tokens = int(merging_max_tokens)
        self.llm_timeout_sec = float(llm_timeout_sec)
        self.recorder = recorder
        self.path = self.directory / SKILLS_FILE
        self.usage_path = self.directory / USAGE_FILE

    def read_all(self) -> list[dict[str, Any]]:
        return read_jsonl(self.path)

    def active(self) -> list[dict[str, Any]]:
        return [row for row in self.read_all() if (row.get("status") or ACTIVE) == ACTIVE]

    def get_active(self, entry_id: str) -> dict[str, Any] | None:
        wanted = str(entry_id).strip()
        for row in self.active():
            if str(row.get("entry_id", "")).strip() == wanted:
                return row
        return None

    def _next_id(self, rows: list[dict[str, Any]]) -> str:
        highest = 0
        for row in rows:
            entry_id = str(row.get("entry_id") or "").strip()
            if entry_id.isdigit():
                highest = max(highest, int(entry_id))
        return str(max(highest, len(rows)) + 1)

    def append(self, content: str) -> dict[str, Any]:
        text = content.strip()
        title, description, trigger = skill_fields(text)
        entry = {
            "entry_id": self._next_id(self.read_all()),
            "timestamp": utc_now(),
            "title": title,
            "description": description,
            "trigger": trigger,
            "content": text,
            "source": self.source,
            "status": ACTIVE,
            "tier": SKILL_TIER,
        }
        append_jsonl(self.path, entry)
        state = self.load_usage()
        state["skills"][entry["entry_id"]] = new_usage_record(entry["entry_id"], state["global_iteration"])
        self.save_usage(state)
        return entry

    def update(self, entry_id: str, **fields: Any) -> bool:
        rows = self.read_all()
        changed = False
        for row in rows:
            if str(row.get("entry_id", "")) == str(entry_id):
                row.update(fields)
                changed = True
        if changed:
            write_text(self.path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        return changed

    def set_status(self, entry_id: str, status: str) -> bool:
        return self.update(entry_id, status=status)

    def load_usage(self) -> dict[str, Any]:
        state: dict[str, Any] = {"global_iteration": 0, "skills": {}}
        if not self.usage_path.is_file():
            return state
        try:
            raw = json.loads(self.usage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return state
        if isinstance(raw, dict):
            state["global_iteration"] = int(raw.get("global_iteration") or 0)
            skills = raw.get("skills")
            if isinstance(skills, dict):
                state["skills"] = {str(k): v for k, v in skills.items() if isinstance(v, dict)}
        return state

    def save_usage(self, state: dict[str, Any]) -> None:
        write_json(self.usage_path, state)

    def bump_iteration(self) -> int:
        state = self.load_usage()
        state["global_iteration"] += 1
        self.save_usage(state)
        return state["global_iteration"]

    def global_iteration(self) -> int:
        return self.load_usage()["global_iteration"]

    def record_usage(self, selected_ids: list[str], *, global_iter: int) -> None:
        selected = {str(x).strip() for x in selected_ids if str(x).strip()}
        state = self.load_usage()
        for row in self.active():
            entry_id = str(row.get("entry_id", "")).strip()
            if not entry_id:
                continue
            record = state["skills"].setdefault(entry_id, new_usage_record(entry_id, global_iter))
            record["times_offered"] += 1
            if entry_id in selected:
                record["times_selected"] += 1
                record["unused_streak"] = 0
                record["last_selected"] = global_iter
            else:
                record["unused_streak"] += 1
        self.save_usage(state)

    def _add_evidence(self, ids: list[str], key: str, *, global_iter: int) -> None:
        wanted = [str(x).strip() for x in ids if str(x).strip()]
        if not wanted:
            return
        state = self.load_usage()
        for entry_id in wanted:
            state["skills"].setdefault(entry_id, new_usage_record(entry_id, global_iter))[key] += 1
        self.save_usage(state)

    def record_offers(self, ids: list[str], *, global_iter: int) -> None:
        self._add_evidence(ids, "promotion_offers", global_iter=global_iter)

    def record_selections(self, ids: list[str], *, global_iter: int) -> None:
        self._add_evidence(ids, "promotion_selections", global_iter=global_iter)

    def record_new_best(self, ids: list[str], *, global_iter: int) -> None:
        self._add_evidence(ids, "new_bests", global_iter=global_iter)
