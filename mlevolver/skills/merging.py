import hashlib
import json
import math
import re
from typing import Any

from mlevolver.prompts import MERGING_SYSTEM_PROMPT, build_merging_user_message
from mlevolver.recorder import append_jsonl, utc_now, write_json
from mlevolver.skills.library import SUPERSEDED, SkillLibrary, skill_fields

EMBEDDINGS_FILE = "embeddings.json"
MERGES_FILE = "merges.jsonl"

_WHOLE_REPLY_FENCE = re.compile(r"\A```[\w+-]*[ \t]*\n(.*?)\n?```\Z", flags=re.DOTALL)
_TITLE_LINE = re.compile(r"(?im)^\s*\**title\**\s*:")
_DETAILS_LINE = re.compile(r"(?im)^\s*\**details\**\s*:")


def embedding_text(skill: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(skill.get("title") or "").strip(),
            str(skill.get("description") or "").strip(),
            f"Trigger: {str(skill.get('trigger') or '').strip()}",
            str(skill.get("content") or "").strip(),
        ]
    ).strip()


def content_hash(skill: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(embedding_text(skill).encode("utf-8")).hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _is_finite_vector(vector: Any) -> bool:
    if not isinstance(vector, list) or not vector:
        return False
    try:
        return all(math.isfinite(float(x)) for x in vector)
    except (TypeError, ValueError):
        return False


def _load_cache(library: SkillLibrary, model: str) -> dict[str, Any]:
    path = library.directory / EMBEDDINGS_FILE
    cache: Any = {}
    if path.is_file():
        try:
            cache = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cache = {}
    if not isinstance(cache, dict) or cache.get("model") != model or not isinstance(cache.get("skills"), dict):
        cache = {"model": model, "updated_at_utc": None, "skills": {}}
    return cache


def embed_skills(library: SkillLibrary, skills: list[dict[str, Any]]) -> dict[str, list[float]]:
    cache = _load_cache(library, library.llm.embed_model)
    cached = cache["skills"]
    by_id = {str(s.get("entry_id") or "").strip(): s for s in skills if str(s.get("entry_id") or "").strip()}
    pending = [
        entry_id
        for entry_id, skill in by_id.items()
        if not (
            isinstance(cached.get(entry_id), dict)
            and cached[entry_id].get("content_hash") == content_hash(skill)
            and _is_finite_vector(cached[entry_id].get("vector"))
        )
    ]
    if pending:
        vectors = library.llm.embed(
            [embedding_text(by_id[entry_id]) for entry_id in pending], timeout=library.llm_timeout_sec
        )
        if len(vectors) != len(pending):
            raise ValueError(f"embedding count mismatch: {len(vectors)} vectors for {len(pending)} skills")
        for entry_id, vector in zip(pending, vectors):
            if not _is_finite_vector(vector):
                cached.pop(entry_id, None)
                continue
            cached[entry_id] = {
                "entry_id": entry_id,
                "content_hash": content_hash(by_id[entry_id]),
                "vector": vector,
            }
        cache["updated_at_utc"] = utc_now()
        write_json(library.directory / EMBEDDINGS_FILE, cache)
    return {
        entry_id: [float(v) for v in cached[entry_id]["vector"]]
        for entry_id in by_id
        if isinstance(cached.get(entry_id), dict) and _is_finite_vector(cached[entry_id].get("vector"))
    }


def find_nearest_skill(library: SkillLibrary, new_skill: dict[str, Any]) -> tuple[str | None, float]:
    new_id = str(new_skill.get("entry_id", "")).strip()
    candidates = [
        s for s in library.active() if str(s.get("entry_id", "")).strip() not in ("", new_id)
    ]
    if not candidates:
        return None, 0.0
    vectors = embed_skills(library, candidates + [dict(new_skill)])
    target = vectors.get(new_id)
    if not target:
        return None, 0.0
    scored = [(entry_id, cosine(target, vector)) for entry_id, vector in vectors.items() if entry_id != new_id]
    if not scored:
        return None, 0.0
    scored.sort(key=lambda item: -item[1])
    return scored[0]


def _strip_outer_fence(text: str) -> str:
    cleaned = text.strip()
    match = _WHOLE_REPLY_FENCE.match(cleaned)
    if match and "```" not in match.group(1):
        return match.group(1).strip()
    return cleaned


def is_well_formed_merge(content: str) -> bool:
    return bool(_TITLE_LINE.search(content) and _DETAILS_LINE.search(content))


def merge_skills(library: SkillLibrary, skills: list[dict[str, Any]]) -> str | None:
    messages = [
        {"role": "system", "content": MERGING_SYSTEM_PROMPT},
        {"role": "user", "content": build_merging_user_message(skills)},
    ]
    raw, tokens, meta = library.llm.chat(
        messages, role="merging", max_tokens=library.merging_max_tokens, timeout=library.llm_timeout_sec
    )
    library.recorder.turn(
        iteration=library.global_iteration(),
        phase="merging",
        messages=messages,
        text=raw,
        meta={"completion_tokens_est": tokens, **(meta or {})},
    )
    if not raw or not str(raw).strip():
        return None
    content = _strip_outer_fence(str(raw)).strip()
    if not content or not is_well_formed_merge(content):
        return None
    return content


def merge_on_write(library: SkillLibrary, new_skill: dict[str, Any]) -> bool:
    try:
        nearest_id, similarity = find_nearest_skill(library, new_skill)
        if nearest_id is None or similarity < library.similarity_threshold:
            return False
        existing = library.get_active(nearest_id)
        if existing is None:
            return False
        content = merge_skills(library, [dict(existing), dict(new_skill)])
        if content is None:
            return False
        title, description, trigger = skill_fields(content)
        new_id = str(new_skill.get("entry_id", ""))
        library.update(
            nearest_id,
            content=content,
            title=title or existing.get("title", ""),
            description=description or existing.get("description", ""),
            trigger=trigger or existing.get("trigger", ""),
        )
        library.set_status(new_id, SUPERSEDED)
        append_jsonl(
            library.directory / MERGES_FILE,
            {
                "timestamp_utc": utc_now(),
                "iteration": library.global_iteration(),
                "source_entry_ids": [str(nearest_id), new_id],
                "merged_entry_id": str(nearest_id),
                "similarity": similarity,
                "detail": f"similarity={similarity:.4f} absorbed_into={nearest_id}",
            },
        )
        return True
    except Exception:
        return False
