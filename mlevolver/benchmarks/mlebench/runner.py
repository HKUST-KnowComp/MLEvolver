from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from mlevolver.benchmarks.mlebench.adapter import RUN_TIMEOUT_SEC, MLEBenchTask
from mlevolver.benchmarks.mlebench.data import (
    PACKAGE_DATA,
    PRIVATE_DIR,
    RAW_DIR,
    competition_dir,
    is_prepared,
    link_run_data,
    recipe_dir,
)
from mlevolver.benchmarks.mlebench.sandbox import landlock_abi, sandbox_paths
from mlevolver.benchmarks.seeds import load_seed_files
from mlevolver.config import AgentConfig
from mlevolver.llm import LLMUnavailableError
from mlevolver.loop import run_task


def check_competitions(competitions: list[str], data_dir: Path) -> list[str]:
    problems: list[str] = []
    for cid in competitions:
        if not (recipe_dir(cid) / "grade.py").is_file():
            problems.append(f"{cid}: no vendored recipe under {recipe_dir(cid)}")
        elif not is_prepared(data_dir, cid):
            problems.append(f"{cid}: data not prepared under {Path(data_dir) / 'competitions' / cid}")
    return problems


def check_sandbox(competitions: list[str], data_dir: Path, out_dir: Path) -> list[str]:
    if landlock_abi() < 1:
        return [
            "Landlock is not available on this kernel (needs Linux >= 5.13 with the landlock LSM); "
            "solutions would be refused. Pass --sandbox off to run them unsandboxed "
            "(they can then read the competitions' private answers)."
        ]
    problems: list[str] = []
    for cid in competitions:
        read_only, read_write = sandbox_paths(Path(out_dir) / cid / "sandbox" / "workspace")
        granted = [Path(p).resolve() for p in read_only + read_write]
        for sub in (PRIVATE_DIR, RAW_DIR):
            hidden = (competition_dir(data_dir, cid) / sub).resolve()
            rule = next((g for g in granted if g == hidden or g in hidden.parents), None)
            if rule is not None:
                problems.append(
                    f"{cid}: {hidden} lies under {rule}, which the sandbox opens to solutions; "
                    "move the data directory (--data-dir) outside it"
                )
    return problems


def load_seeds(competitions: list[str], seed_set: str | Path) -> dict[str, str]:
    bundled = PACKAGE_DATA / "seeds"
    if seed_set in ("default", "mle_chance_v1"):
        directory = bundled
    else:
        directory = Path(seed_set)
        if not directory.is_dir() and directory.name == str(seed_set):
            directory = bundled / directory
    files = {cid: Path(cid) / "solution.py" for cid in competitions}
    return load_seed_files(directory, files)


def run_competitions(
    competitions: list[str],
    config: AgentConfig,
    llm: Any,
    out_dir: Path,
    *,
    data_dir: Path,
    iterations: int,
    seeds: dict[str, str],
    run_timeout: int = RUN_TIMEOUT_SEC,
    solution_gpus: str | None = None,
    sandbox: bool = True,
    hidden_env: Iterable[str] = (),
) -> list[Any]:
    data_dir = Path(data_dir).resolve()
    out_dir = Path(out_dir)
    results = []
    for cid in competitions:
        task_dir = out_dir / cid
        task_dir.mkdir(parents=True, exist_ok=False)
        run_root = task_dir / "sandbox"
        workspace = run_root / "workspace"
        workspace.mkdir(parents=True)
        (run_root / "tmp").mkdir()
        link_run_data(run_root, data_dir, cid)
        benchmark = MLEBenchTask(
            cid,
            data_dir=data_dir,
            workspace=workspace,
            run_timeout=run_timeout,
            solution_gpus=solution_gpus,
            sandbox=sandbox,
            seed_solution=seeds.get(cid),
            hidden_env=hidden_env,
        )
        print(f"[mlebench] {cid}: {config.name}, {iterations} iterations, seed {'on' if cid in seeds else 'off'}", flush=True)
        try:
            result = run_task(benchmark, config, llm, task_dir, iterations=iterations)
        except LLMUnavailableError:
            print(f"[mlebench] {cid}: the LLM endpoint is unavailable; stopping the batch", flush=True)
            raise
        print(f"[mlebench] {cid}: {result.status}", flush=True)
        results.append(result)
    return results
