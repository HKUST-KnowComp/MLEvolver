from pathlib import Path


def load_seed_files(directory: Path, files: dict[str, Path]) -> dict[str, str]:
    """Load the selected tasks' seed solutions before starting the run."""
    root = directory.resolve()
    seeds = {}
    errors = []
    for task, relative in files.items():
        path = root / relative
        if relative.is_absolute() or not path.resolve().is_relative_to(root):
            errors.append(f"{task}: seed path outside {root}")
            continue
        try:
            code = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{task}: cannot read {path} ({exc})")
            continue
        if not code.strip():
            errors.append(f"{task}: empty seed file {path}")
            continue
        seeds[task] = code
    if errors:
        raise ValueError("Invalid seed solutions (use --no-seed to skip seeding):\n  " + "\n  ".join(errors))
    return seeds
