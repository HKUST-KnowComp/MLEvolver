from __future__ import annotations

import importlib.util
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable

import yaml

import mlebench

RAW_DIR = "raw"
PUBLIC_DIR = "public"
PRIVATE_DIR = "private"
PREPARED_MARKER = ".phase2_prepared.json"
SAMPLE_SUBMISSION_FILENAMES = (
    "sample_submission.csv",
    "sampleSubmission.csv",
    "sample_submission_null.csv",
)
PACKAGE_DATA = Path(__file__).resolve().parent / "data"
COMPETITION_LISTS = ("grid10", "lite22")


class RecipeError(RuntimeError):
    pass


def mlebench_root() -> Path:
    return Path(mlebench.__file__).resolve().parent


def recipe_dir(competition_id: str) -> Path:
    return mlebench_root() / "competitions" / competition_id.strip()


def competition_dir(data_dir: Path, competition_id: str) -> Path:
    cid = competition_id.strip()
    if not cid or "/" in cid or "\\" in cid:
        raise ValueError(f"invalid competition_id: {competition_id!r}")
    return Path(data_dir) / "competitions" / cid


def uses_public_prepared_layout(comp_dir: Path) -> bool:
    pub = comp_dir / PUBLIC_DIR
    if (pub / PREPARED_MARKER).is_file():
        return True
    has_sample = any((pub / name).is_file() for name in SAMPLE_SUBMISSION_FILENAMES)
    return has_sample and (
        (pub / "train.csv").is_file() or (pub / "train.json").is_file() or (pub / "images").is_dir()
    )


def find_train_csv(comp_dir: Path) -> Path | None:
    pub = comp_dir / PUBLIC_DIR
    if uses_public_prepared_layout(comp_dir):
        p = pub / "train.csv"
        if p.is_file():
            return p
    for base in (comp_dir, comp_dir / RAW_DIR):
        p = base / "train.csv"
        if p.is_file():
            return p
    return None


def find_sample_submission_csv(comp_dir: Path) -> Path | None:
    pub = comp_dir / PUBLIC_DIR
    if uses_public_prepared_layout(comp_dir):
        for name in SAMPLE_SUBMISSION_FILENAMES:
            p = pub / name
            if p.is_file():
                return p
    for base in (comp_dir, comp_dir / RAW_DIR):
        for name in SAMPLE_SUBMISSION_FILENAMES:
            p = base / name
            if p.is_file():
                return p
    return None


def load_recipe_config(competition_id: str) -> dict[str, Any]:
    cfg_path = recipe_dir(competition_id) / "config.yaml"
    if not cfg_path.is_file():
        raise RecipeError(f"Missing MLE-Bench recipe config: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RecipeError(f"config.yaml must be a mapping: {cfg_path}")
    return data


def import_recipe_callable(dotted: str, *, role: str = "callable") -> Callable[..., Any]:
    dotted = dotted.strip()
    mod_part, sep, qualname = dotted.partition(":")
    if not sep or not qualname:
        raise RecipeError(f"{role} must be 'module.path:callable', got {dotted!r}")
    prefix = "mlebench.competitions."
    if not mod_part.startswith(prefix):
        raise RecipeError(f"{role} must start with {prefix!r}, got {mod_part!r}")
    competition_id, _, module_name = mod_part[len(prefix):].rpartition(".")
    if not competition_id or not module_name:
        raise RecipeError(f"Could not parse competition id / module from {mod_part!r}")
    py_file = recipe_dir(competition_id) / f"{module_name}.py"
    if not py_file.is_file():
        raise RecipeError(f"Module file not found: {py_file}")
    safe = f"_mlebench_{competition_id.replace('-', '_')}_{module_name}"
    spec = importlib.util.spec_from_file_location(safe, py_file)
    if spec is None or spec.loader is None:
        raise RecipeError(f"Could not load module spec for {py_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, qualname, None)
    if fn is None or not callable(fn):
        raise RecipeError(f"No callable {qualname!r} in {py_file}")
    return fn


def _extract_all_zips(directory: Path) -> None:
    for _ in range(3):
        zips = list(directory.glob("*.zip"))
        if not zips:
            break
        for zpath in zips:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(directory)
            zpath.unlink(missing_ok=True)


def download(competition_id: str, data_dir: Path) -> Path:
    comp = competition_dir(data_dir, competition_id)
    for sub in (RAW_DIR, PUBLIC_DIR, PRIVATE_DIR):
        (comp / sub).mkdir(parents=True, exist_ok=True)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.competition_download_files(competition_id.strip(), path=str(comp / RAW_DIR), quiet=False, force=False)
    _extract_all_zips(comp / RAW_DIR)
    print(f"[mlebench] downloaded {competition_id} into {comp / RAW_DIR}", flush=True)
    return comp


def prepare(competition_id: str, data_dir: Path, *, force: bool = False) -> Path:
    cid = competition_id.strip()
    comp = competition_dir(data_dir, cid)
    raw, public, private = comp / RAW_DIR, comp / PUBLIC_DIR, comp / PRIVATE_DIR
    if not raw.is_dir():
        raise RecipeError(f"Missing raw directory (download first): {raw}")
    preparer_ref = load_recipe_config(cid).get("preparer")
    if not preparer_ref or not isinstance(preparer_ref, str):
        raise RecipeError(f"config.yaml missing preparer string for {cid!r}")
    if force:
        for d in (public, private):
            if d.is_dir():
                shutil.rmtree(d)
    prepare_fn = import_recipe_callable(preparer_ref, role="preparer")
    prepare_fn(raw.resolve(), public.resolve(), private.resolve())
    desc = recipe_dir(cid) / "description.md"
    public.mkdir(parents=True, exist_ok=True)
    if desc.is_file() and desc.stat().st_size > 0:
        shutil.copyfile(desc, public / "DESCRIPTION.md")
    meta = {
        "competition_id": cid,
        "preparer": preparer_ref.strip(),
        "raw": str(raw.resolve()),
        "public": str(public.resolve()),
        "private": str(private.resolve()),
    }
    (public / PREPARED_MARKER).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[mlebench] prepared {cid}: public={public} private={private}", flush=True)
    return comp


def is_prepared(data_dir: Path, competition_id: str) -> bool:
    return uses_public_prepared_layout(competition_dir(data_dir, competition_id))


def link_run_data(run_root: Path, data_dir: Path, competition_id: str) -> None:
    view = run_root / "data"
    if view.exists() or view.is_symlink():
        return
    public = competition_dir(data_dir, competition_id).resolve() / PUBLIC_DIR
    link = view / "competitions" / competition_id / PUBLIC_DIR
    link.parent.mkdir(parents=True)
    os.symlink(public, link)


def load_competition_list(spec: str) -> list[str]:
    spec = spec.strip()
    if spec in COMPETITION_LISTS:
        text = (PACKAGE_DATA / "lists" / f"{spec}.txt").read_text(encoding="utf-8")
    elif Path(spec).is_file():
        text = Path(spec).read_text(encoding="utf-8")
    else:
        text = spec.replace(",", "\n")
    ids: list[str] = []
    for line in text.splitlines():
        cid = line.split(",")[0].strip()
        if cid and not cid.startswith("#") and cid not in ids:
            ids.append(cid)
    return ids
