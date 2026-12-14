import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LLM_CALLS_FILE = "llm_calls.jsonl"
ATTEMPTS_FILE = "attempts.jsonl"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def code_sha256(code: str | None) -> str:
    return hashlib.sha256((code or "").strip().encode("utf-8")).hexdigest()


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def write_json(path: Path, obj: Any) -> None:
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


class Recorder:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def turn(
        self,
        *,
        iteration: int,
        phase: str,
        messages: list[dict[str, str]],
        text: str | None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        extra = dict(meta or {})
        row = {
            "wall_time_utc": utc_now(),
            "iteration": iteration,
            "phase": phase,
            "messages": list(messages),
            "assistant_text": text,
            "assistant_reasoning": extra.pop("assistant_reasoning", None),
            "prompt_tokens": as_int(extra.pop("prompt_tokens_est", None)),
            "completion_tokens": as_int(extra.pop("completion_tokens_est", None)),
            "total_tokens": as_int(extra.pop("total_tokens_est", None)),
            "meta": extra,
        }
        append_jsonl(self.directory / LLM_CALLS_FILE, row)

    def attempt(self, row: dict[str, Any]) -> None:
        append_jsonl(self.directory / ATTEMPTS_FILE, row)

    def write_json(self, name: str, obj: Any) -> None:
        write_json(self.directory / name, obj)

    def write_text(self, name: str, text: str) -> None:
        write_text(self.directory / name, text)
