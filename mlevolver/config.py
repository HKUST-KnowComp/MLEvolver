from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

CONTEXT_BUDGET = 32000

CONTEXTS = ("truncation", "folding", "compaction")


@dataclass(frozen=True)
class AgentConfig:
    name: str
    context: str
    skills: bool = True
    deletion: bool = False
    deletion_threshold: int = 5
    merging: bool = False
    similarity_threshold: float = 0.8
    promotion: bool = False
    iterations: int | None = None
    seed: bool | None = None


@dataclass(frozen=True)
class BenchmarkSettings:
    name: str
    coder_max_tokens: int = 40960
    action_selector_max_tokens: int = 24576
    skill_picker_max_tokens: int = 20480
    skill_writer_max_tokens: int = 12288
    digest_max_tokens: int = 8192
    promoter_max_tokens: int = 8192
    compaction_coder_only: bool = False
    compaction_reasoning_cap: int | None = 10000
    compaction_metrics_in_history: bool = True
    skill_writer_gate: bool = True
    skill_picker_cap: int = 10
    compaction_max_tokens: int = 8192
    merging_max_tokens: int = 65536
    llm_timeout_sec: float = 600.0
    max_fatal_errors: int = 3


KERNELBENCH_SETTINGS = BenchmarkSettings(name="kernelbench")
MLEBENCH_SETTINGS = BenchmarkSettings(name="mlebench")

_BOOL_KEYS = ("skills", "deletion", "merging", "promotion")


def _config_path(name_or_path: str) -> Path:
    given = Path(name_or_path)
    if given.is_file():
        return given
    candidates = [
        Path.cwd() / "configs" / f"{name_or_path}.yaml",
        Path(__file__).resolve().parents[1] / "configs" / f"{name_or_path}.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(p) for p in [given, *candidates])
    raise FileNotFoundError(f"config {name_or_path!r} not found (tried {tried})")


def _check_types(values: dict[str, Any], path: Path) -> None:
    for key in ("name", "context"):
        if not isinstance(values.get(key), str) or not values[key].strip():
            raise ValueError(f"{path}: {key!r} must be a non-empty string")
    for key in _BOOL_KEYS:
        if key in values and not isinstance(values[key], bool):
            raise ValueError(f"{path}: {key!r} must be true or false")
    if "seed" in values and values["seed"] is not None and not isinstance(values["seed"], bool):
        raise ValueError(f"{path}: 'seed' must be true, false or null")
    threshold = values.get("deletion_threshold", 5)
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise ValueError(f"{path}: 'deletion_threshold' must be an integer")
    similarity = values.get("similarity_threshold", 0.8)
    if isinstance(similarity, bool) or not isinstance(similarity, (int, float)):
        raise ValueError(f"{path}: 'similarity_threshold' must be a number")
    iterations = values.get("iterations")
    if iterations is not None and (isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1):
        raise ValueError(f"{path}: 'iterations' must be a positive integer or null")


def load_config(name_or_path: str) -> AgentConfig:
    path = _config_path(name_or_path)
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a mapping of config keys")
    known = {f.name for f in fields(AgentConfig)}
    unknown = sorted(str(k) for k in values if k not in known)
    if unknown:
        raise ValueError(f"{path}: unknown config keys {unknown}; allowed {sorted(known)}")
    _check_types(values, path)
    if "similarity_threshold" in values:
        values["similarity_threshold"] = float(values["similarity_threshold"])
    config = AgentConfig(**values)
    if config.context not in CONTEXTS:
        raise ValueError(f"{path}: context must be one of {list(CONTEXTS)}, got {config.context!r}")
    if not config.skills:
        for key in ("deletion", "merging", "promotion"):
            if getattr(config, key):
                raise ValueError(f"{path}: {key!r} requires skills: true")
    if config.deletion and config.deletion_threshold < 1:
        raise ValueError(f"{path}: deletion_threshold must be >= 1 when deletion is on")
    return config
