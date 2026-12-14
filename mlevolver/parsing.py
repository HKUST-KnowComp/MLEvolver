import json
import re
from collections.abc import Iterable
from typing import Any

from mlevolver.prompts import ACTIONS


def _iter_fenced_blocks(raw: str) -> tuple[list[tuple[str, str]], str | None]:
    lines = raw.splitlines()
    blocks: list[tuple[str, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith("```"):
            header = stripped[3:].strip()
            lang = header.lower() if header else ""
            i += 1
            start = i
            while i < n and lines[i].strip() != "```":
                i += 1
            if i >= n:
                return blocks, "Unclosed code fence"
            body = "\n".join(lines[start:i])
            blocks.append((lang, body))
            i += 1
        else:
            i += 1
    return blocks, None


def extract_python_code(raw: str | None) -> tuple[str | None, str | None]:
    if raw is None or not str(raw).strip():
        return None, "Empty model output"

    text = str(raw)
    blocks, err = _iter_fenced_blocks(text)
    if err:
        return None, err
    if not blocks:
        m = re.findall(
            r"```(?:python|py)\s+(.*?)```",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if m:
            code = m[-1].strip()
            return (code, None) if code else (None, "Empty code fence")
        return None, "No fenced code block found"

    py_blocks = [b for lang, b in blocks if lang in ("python", "py")]
    if py_blocks:
        code = py_blocks[-1].strip()
        return (code, None) if code else (None, "Empty python fence")

    generic = [b for lang, b in blocks if lang == ""]
    if generic:
        code = generic[-1].strip()
        return (code, None) if code else (None, "Empty code fence")

    code = blocks[-1][1].strip()
    return (code, None) if code else (None, "Empty code fence")


def _strip_fence(text: str) -> str:
    if "```json" in text:
        return text.split("```json")[1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[1].split("```")[0].strip()
    return text


_ID_LABEL_RE = re.compile(r"^id(?:[\s=:_\-]+|(?=\d))", re.IGNORECASE)


def canonicalize_skill_id(raw: str | None, valid_ids: Iterable[str]) -> str:
    valid = valid_ids if isinstance(valid_ids, (set, frozenset)) else set(valid_ids)
    s = (raw or "").strip()
    if not s or s in valid:
        return s
    stripped = _ID_LABEL_RE.sub("", s).strip()
    if stripped and stripped in valid:
        return stripped
    return s


def parse_skill_picker_response(
    raw_text: str | None,
    valid_ids: list[str],
    max_skills: int,
) -> list[str]:
    valid = set(valid_ids)
    if not raw_text or not valid:
        return []

    selected: list[str] = []
    text = raw_text.strip()
    parsed: Any = None
    try:
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        parsed = json.loads(text)
    except Exception:
        parsed = None

    candidate_ids: list[str] = []
    answered = False
    if isinstance(parsed, dict):
        for key in ("selected_entry_ids", "entry_ids", "selected_ids", "ids"):
            maybe_list = parsed.get(key)
            if isinstance(maybe_list, list):
                candidate_ids = [str(item).strip() for item in maybe_list]
                answered = True
                break
    elif isinstance(parsed, list):
        candidate_ids = [str(item).strip() for item in parsed]
        answered = True

    if not answered and not candidate_ids:
        for skill_id in valid_ids:
            if skill_id and skill_id in text:
                candidate_ids.append(skill_id)

    seen: set[str] = set()
    for skill_id in candidate_ids:
        skill_id = canonicalize_skill_id(skill_id, valid)
        if skill_id in valid and skill_id not in seen:
            selected.append(skill_id)
            seen.add(skill_id)
        if max_skills > 0 and len(selected) >= max_skills:
            break
    return selected


def parse_attempt_retrieval_response(
    raw_text: str | None,
    *,
    valid_ids: Iterable[str],
) -> tuple[list[str], str]:
    valid = set(valid_ids)
    if not raw_text or not valid:
        return [], "unparseable"

    text = raw_text.strip()
    if "```python" in text.lower():
        return [], "code_fence"

    text = _strip_fence(text)
    try:
        parsed: Any = json.loads(text)
    except Exception:
        parsed = None

    candidate_ids: list[str] = []
    answered = False
    if isinstance(parsed, dict):
        for key in ("unfold_round_ids", "round_ids", "selected_round_ids", "ids"):
            maybe_list = parsed.get(key)
            if isinstance(maybe_list, list):
                candidate_ids = [str(item).strip() for item in maybe_list]
                answered = True
                break
    elif isinstance(parsed, list):
        candidate_ids = [str(item).strip() for item in parsed]
        answered = True

    if not answered and not candidate_ids:
        for attempt_id in sorted(valid):
            if attempt_id and attempt_id in text:
                candidate_ids.append(attempt_id)

    selected: list[str] = []
    seen: set[str] = set()
    for attempt_id in candidate_ids:
        if attempt_id in valid and attempt_id not in seen:
            selected.append(attempt_id)
            seen.add(attempt_id)
    if selected:
        return selected, "ok"
    if answered and not candidate_ids:
        return [], "empty"
    if candidate_ids:
        return [], "no_valid_ids"
    return [], "unparseable"


def get_fallback_action(
    iteration: int,
    history: list,
    is_last_correct: bool,
    *,
    has_prior_attempt: bool = False,
) -> str:
    if iteration <= 1 and not has_prior_attempt:
        return "propose_new"
    if (history or has_prior_attempt) and is_last_correct:
        return "refine_current"
    return "debug_current"


def parse_requested_skills(raw_text: str | None) -> list[str]:
    if not raw_text:
        return []
    try:
        parsed: Any = json.loads(_strip_fence(raw_text.strip()))
    except Exception:
        return []
    if not isinstance(parsed, dict):
        return []
    raw = parsed.get("write_skills")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            for key in ("topic", "title", "name", "skill"):
                v = item.get(key)
                if isinstance(v, str) and v.strip():
                    out.append(v.strip())
                    break
    return out


def parse_promoter_response(
    raw_text: str | None, valid_ids: Iterable[str]
) -> tuple[list[str], str]:
    if not raw_text:
        return [], ""
    valid = set(valid_ids)
    try:
        parsed: Any = json.loads(_strip_fence(raw_text.strip()))
    except Exception:
        return [], ""
    if not isinstance(parsed, dict):
        return [], ""
    raw = parsed.get("promote_entry_ids")
    if isinstance(raw, (str, int)):
        raw = [raw]
    if not isinstance(raw, list):
        return [], ""
    rationale = parsed.get("rationale")
    rationale = rationale.strip() if isinstance(rationale, str) else ""
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, dict):
            item = item.get("entry_id") or item.get("id")
        if item is None:
            continue
        skill_id = str(item).strip()
        if skill_id and skill_id in valid and skill_id not in seen:
            seen.add(skill_id)
            out.append(skill_id)
    return out, rationale


def parse_action_selector_response(raw_text: str | None) -> tuple[str | None, str | None]:
    if not raw_text:
        return None, None

    text = raw_text.strip()
    try:
        text = _strip_fence(text)
        parsed: Any = json.loads(text)
    except Exception:
        parsed = None

    action: str | None = None
    rationale: str | None = None
    if isinstance(parsed, dict):
        raw_action = parsed.get("action")
        if isinstance(raw_action, str):
            action = raw_action.strip().lower()
        raw_rat = parsed.get("rationale")
        if isinstance(raw_rat, str):
            rationale = raw_rat.strip()

    if action not in ACTIONS:
        for candidate in ACTIONS:
            if candidate in text.lower():
                action = candidate
                break

    if action not in ACTIONS:
        return None, rationale
    return action, rationale
