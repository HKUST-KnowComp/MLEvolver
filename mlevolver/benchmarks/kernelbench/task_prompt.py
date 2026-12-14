import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

PROMPTS_DIR = Path(__file__).resolve().parent / "data" / "prompts"
PROMPTS_TOML = PROMPTS_DIR / "prompts.toml"
UPSTREAM_PROMPTS_PREFIX = "src/kernelbench/prompts/"
BACKEND = "cuda"
OPTION = "one_shot"
PRECISION = "fp32"


def _resolve_example(rel: str) -> Path:
    if not rel.startswith(UPSTREAM_PROMPTS_PREFIX):
        raise FileNotFoundError(f"example path {rel!r} is not under {UPSTREAM_PROMPTS_PREFIX}")
    path = PROMPTS_DIR / rel[len(UPSTREAM_PROMPTS_PREFIX):]
    if not path.is_file():
        raise FileNotFoundError(f"one-shot example {path} is missing")
    return path


def _read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _compose_blocks(data: dict[str, Any], keys: list[str]) -> str:
    text_parts = []
    for key in keys:
        node: Any = data
        for part in key.split("."):
            if part not in node:
                raise KeyError(f"compose key not found: {key}")
            node = node[part]
        if not isinstance(node, str):
            raise TypeError(f"compose key must resolve to string: {key}")
        text_parts.append(node.strip() + "\n")
    return "\n".join(text_parts).strip() + "\n"


def build_task_prompt(ref_arch_src: str) -> str:
    with open(PROMPTS_TOML, "rb") as fh:
        data = tomllib.load(fh)
    backend_data = data["backends"][BACKEND]
    option_data = data["options"][OPTION]
    shared = data.get("shared", {})
    backend_display = backend_data.get("backend_display", BACKEND.upper())

    problem_statement = shared.get("problem_statement", "").format(backend_display=backend_display)
    instruction = shared.get("instruction", "").format(backend_display=backend_display)
    context = {
        "ref_arch_src": ref_arch_src,
        "backend": BACKEND.upper(),
        "backend_display": backend_display,
        "problem_statement": problem_statement,
        "instruction": instruction,
    }
    precision_data = data["precision"][PRECISION]
    context["precision_display"] = precision_data.get("precision_display", PRECISION.upper())

    example_entry_template = _compose_blocks(data, ["templates.common.example_entry_template"]).strip()
    intro_one_shot = _compose_blocks(data, ["templates.common.example_intro_one_shot"]).strip()
    intro_one_shot = intro_one_shot.format(backend_display=backend_display)
    ex_arch_path = _resolve_example(
        backend_data.get("few_shot_example_arch") or shared.get("few_shot_example_arch")
    )
    ex_new_path = _resolve_example(backend_data["one_shot_new_arch"])
    example_entry = example_entry_template.format(
        example_label="Example:",
        input_code=_read_text(ex_arch_path),
        output_code=_read_text(ex_new_path),
        backend_display=backend_display,
    )
    context["examples_intro"] = intro_one_shot
    context["examples_entries"] = example_entry.strip()

    prompt_parts = []
    for component in option_data["components"]:
        if component == "problem_statement":
            prompt_parts.append(context["problem_statement"])
        elif component == "instruction":
            prompt_parts.append(context["instruction"])
        else:
            prompt_parts.append(_compose_blocks(data, [f"templates.common.{component}"]))
    prompt_text = "\n".join(prompt_parts).strip() + "\n"
    return prompt_text.format(**context).strip() + "\n"
