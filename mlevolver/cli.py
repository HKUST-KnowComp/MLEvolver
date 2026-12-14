import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mlevolver.config import CONTEXT_BUDGET, AgentConfig, load_config
from mlevolver.recorder import utc_now, write_json

KERNELBENCH_ITERATIONS = 50
MLEBENCH_ITERATIONS = 100
RUN_CONFIG_FILE = "run_config.json"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {text!r}")
    return value


def _on_off(text: str) -> bool:
    if text not in ("on", "off"):
        raise argparse.ArgumentTypeError(f"expected on or off, got {text!r}")
    return text == "on"


def _fresh_dir(path: Path) -> Path:
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise SystemExit(f"error: {path} already exists; choose a new --out directory")
    return path


def _resolve_iterations(flag: int | None, config: AgentConfig, default: int) -> int:
    if flag is not None:
        return flag
    if config.iterations is not None:
        return config.iterations
    return default


def _resolve_seed(no_seed: bool, config: AgentConfig) -> bool:
    if no_seed:
        return False
    if config.seed is not None:
        return config.seed
    return True


def _error(exc: Exception) -> int:
    print(f"error: {exc}", file=sys.stderr, flush=True)
    return 2


def _load_env() -> list[str]:
    from dotenv import dotenv_values, load_dotenv

    path = Path.cwd() / ".env"
    load_dotenv(path)
    return list(dotenv_values(path))


def _start_llm() -> Any:
    from mlevolver import tokens
    from mlevolver.llm import client_from_env

    llm = client_from_env()
    tokens.configure(llm.spec.encoding, llm.spec.prompt_overhead)
    return llm


def _model_record(llm: Any) -> dict[str, Any]:
    return {
        "model_id": llm.model_id,
        "spec": asdict(llm.spec),
        "base_url": llm.base_url,
        "max_tokens_param": llm.max_tokens_param,
        "embed_model": llm.embed_model,
        "embed_base_url": llm.embed_base_url,
    }


def _announce(benchmark: str, config: AgentConfig, llm: Any, values: dict[str, Any]) -> None:
    spec = llm.spec
    print(
        f"[mlevolver] {benchmark}: config {config.name} (context {config.context}, skills {config.skills}, "
        f"deletion {config.deletion}, merging {config.merging}, promotion {config.promotion})",
        flush=True,
    )
    print(
        f"[mlevolver] model {llm.model_id}: api {spec.api}, reasoning effort {spec.reasoning_effort}",
        flush=True,
    )
    print("[mlevolver] " + ", ".join(f"{k} {v}" for k, v in values.items()), flush=True)


def kernelbench_run(args: argparse.Namespace) -> int:
    from mlevolver.benchmarks.kernelbench import runner
    from mlevolver.llm import LLMUnavailableError

    try:
        config = load_config(args.config)
        out = _fresh_dir(args.out)
        problems = runner.resolve_problems(args.problems)
        iterations = _resolve_iterations(args.iterations, config, KERNELBENCH_ITERATIONS)
        seeded = _resolve_seed(args.no_seed, config)
        seeds = runner.resolve_seeds(problems, args.seed_set) if seeded else {}
        runner.check_nvcc()
        gpu = runner.select_gpu(args.gpu)
        if args.reference_cache:
            runner.check_reference_cache(problems, args.reference_cache, eval_timeout=args.eval_timeout)
        _load_env()
        llm = _start_llm()
    except (ValueError, FileNotFoundError) as exc:
        return _error(exc)
    values = {
        "problems": len(problems),
        "iterations": iterations,
        "seed": args.seed_set if seeded else "off",
        "context budget": args.context_budget,
        "gpu": f"CUDA_VISIBLE_DEVICES={gpu}",
        "out": str(out),
    }
    _announce("kernelbench", config, llm, values)
    write_json(out / RUN_CONFIG_FILE, {
        "benchmark": "kernelbench",
        "created_utc": utc_now(),
        "argv": sys.argv,
        "config": asdict(config),
        "iterations": iterations,
        "seed": seeded,
        "seed_set": str(args.seed_set) if seeded else None,
        "problems_spec": args.problems,
        "problems": [p.key for p in problems],
        "context_budget": args.context_budget,
        "gpu": gpu,
        "eval_timeout": args.eval_timeout,
        "reference_cache": str(args.reference_cache) if args.reference_cache else None,
        "model": _model_record(llm),
    })
    try:
        rows = runner.run_problems(
            problems,
            config,
            llm,
            out,
            iterations=iterations,
            seeds=seeds,
            seed_set=args.seed_set,
            eval_timeout=args.eval_timeout,
            reference_cache=args.reference_cache,
            context_budget=args.context_budget,
        )
    except LLMUnavailableError as exc:
        print(f"[mlevolver] the LLM endpoint is unavailable; stopped: {exc}", file=sys.stderr, flush=True)
        return 3
    failed = [row["task_key"] for row in rows if row.get("status") != "ok"]
    print(f"[mlevolver] {len(rows) - len(failed)}/{len(rows)} problems ok; score with: "
          f"mlevolver kernelbench score {out}", flush=True)
    if failed:
        print(f"[mlevolver] not ok: {', '.join(failed)}", flush=True)
    return 1 if failed else 0


def kernelbench_reference(args: argparse.Namespace) -> int:
    import tempfile

    from mlevolver.benchmarks.kernelbench import runner
    from mlevolver.benchmarks.kernelbench.reference import reference_for_problem

    try:
        gpu = runner.select_gpu(args.gpu)
        problems = runner.resolve_problems(args.problems)
    except (ValueError, FileNotFoundError) as exc:
        return _error(exc)
    print(f"[kernelbench] CUDA_VISIBLE_DEVICES={gpu}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for index, problem in enumerate(problems, start=1):
        with tempfile.TemporaryDirectory() as scratch:
            doc = reference_for_problem(
                problem.path.read_text(encoding="utf-8"),
                level=problem.level,
                problem_id=problem.problem_id,
                task_dir=Path(scratch),
                cache_dir=out,
                gpu_timeout_s=args.eval_timeout,
            )
        if doc is None:
            failed.append(problem.key)
            print(f"[kernelbench] ({index}/{len(problems)}) {problem.key}: reference timing failed", flush=True)
        else:
            print(f"[kernelbench] ({index}/{len(problems)}) {problem.key}: {doc['median_ms']} ms", flush=True)
    return 1 if failed else 0


def kernelbench_score(args: argparse.Namespace) -> int:
    from mlevolver.benchmarks.kernelbench import score

    try:
        result = score.score_runs([Path(d) for d in args.run_dirs], every=args.every, decoy_filter=not args.no_decoy_filter)
    except (ValueError, FileNotFoundError) as exc:
        return _error(exc)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(score.format_score_table(result))
    return 0


def _competitions(spec: str) -> list[str]:
    from mlevolver.benchmarks.mlebench.data import load_competition_list

    ids = load_competition_list(spec)
    if not ids:
        raise SystemExit(f"error: no competitions selected by {spec!r}")
    return ids


def mlebench_download(args: argparse.Namespace) -> int:
    from mlevolver.benchmarks.mlebench import data

    _load_env()
    for cid in _competitions(args.competitions):
        data.download(cid, Path(args.data_dir))
    return 0


def mlebench_prepare(args: argparse.Namespace) -> int:
    from mlevolver.benchmarks.mlebench import data

    for cid in _competitions(args.competitions):
        data.prepare(cid, Path(args.data_dir), force=args.force)
    return 0


def mlebench_run(args: argparse.Namespace) -> int:
    from mlevolver.benchmarks.mlebench import runner
    from mlevolver.llm import LLMUnavailableError

    try:
        config = load_config(args.config)
        out = _fresh_dir(args.out)
        competitions = _competitions(args.competitions)
        iterations = _resolve_iterations(args.iterations, config, MLEBENCH_ITERATIONS)
        seeded = _resolve_seed(args.no_seed, config)
        data_dir = Path(args.data_dir).resolve()
        problems = runner.check_competitions(competitions, data_dir)
        if args.sandbox:
            problems += runner.check_sandbox(competitions, data_dir, out)
        if problems:
            raise SystemExit("error: cannot run:\n  " + "\n  ".join(problems))
        seeds = runner.load_seeds(competitions, args.seed_set) if seeded else {}
        hidden_env = _load_env()
        llm = _start_llm()
    except (ValueError, FileNotFoundError) as exc:
        return _error(exc)
    values = {
        "competitions": len(competitions),
        "iterations": iterations,
        "seed": args.seed_set if seeded else "off",
        "context budget": CONTEXT_BUDGET,
        "sandbox": "on" if args.sandbox else "off",
        "out": str(out),
    }
    _announce("mlebench", config, llm, values)
    write_json(out / RUN_CONFIG_FILE, {
        "benchmark": "mlebench",
        "created_utc": utc_now(),
        "argv": sys.argv,
        "config": asdict(config),
        "iterations": iterations,
        "seed": seeded,
        "seed_set": str(args.seed_set) if seeded else None,
        "competitions_spec": args.competitions,
        "competitions": competitions,
        "context_budget": CONTEXT_BUDGET,
        "data_dir": str(data_dir),
        "run_timeout": args.run_timeout,
        "solution_gpus": args.solution_gpus,
        "sandbox": args.sandbox,
        "model": _model_record(llm),
    })
    try:
        results = runner.run_competitions(
            competitions,
            config,
            llm,
            out,
            data_dir=data_dir,
            iterations=iterations,
            seeds=seeds,
            run_timeout=args.run_timeout,
            solution_gpus=args.solution_gpus,
            sandbox=args.sandbox,
            hidden_env=hidden_env,
        )
    except LLMUnavailableError as exc:
        print(f"[mlevolver] the LLM endpoint is unavailable; stopped: {exc}", file=sys.stderr, flush=True)
        return 3
    failed = [r.task_key for r in results if r.status != "ok"]
    print(f"[mlevolver] {len(results) - len(failed)}/{len(results)} competitions ok; score with: "
          f"mlevolver mlebench score {out}", flush=True)
    if failed:
        print(f"[mlevolver] not ok: {', '.join(failed)}", flush=True)
    return 1 if failed else 0


def mlebench_score(args: argparse.Namespace) -> int:
    from mlevolver.benchmarks.mlebench import score

    competitions = _competitions(args.competitions) if args.competitions else None
    try:
        result = score.score_runs(
            [Path(d) for d in args.run_dirs],
            every=args.every,
            competitions=competitions,
        )
    except (ValueError, FileNotFoundError) as exc:
        return _error(exc)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(score.format_report(result))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlevolver")
    benchmarks = parser.add_subparsers(dest="benchmark", required=True)

    kb = benchmarks.add_parser("kernelbench").add_subparsers(dest="command", required=True)
    run = kb.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--problems", default="subset", help="subset (default), level3, a CSV path, or problem IDs")
    run.add_argument("--gpu")
    run.add_argument("--iterations", type=_positive_int)
    run.add_argument("--no-seed", action="store_true")
    run.add_argument("--seed-set", default="default", help="custom seed directory with levelN/<problem filename>")
    run.add_argument("--context-budget", type=_positive_int, default=CONTEXT_BUDGET)
    run.add_argument("--eval-timeout", type=float, default=900.0)
    run.add_argument("--reference-cache", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.set_defaults(func=kernelbench_run)
    ref = kb.add_parser("reference")
    ref.add_argument("--problems", default="subset", help="subset (default), level3, a CSV path, or problem IDs")
    ref.add_argument("--gpu")
    ref.add_argument("--eval-timeout", type=float, default=900.0)
    ref.add_argument("--out", type=Path, required=True)
    ref.set_defaults(func=kernelbench_reference)
    kscore = kb.add_parser("score")
    kscore.add_argument("run_dirs", nargs="+")
    kscore.add_argument("--every", type=_positive_int, default=5, help="iterations between scores (default: 5, always include the last iteration)")
    kscore.add_argument("--no-decoy-filter", action="store_true")
    kscore.add_argument("--json", action="store_true")
    kscore.set_defaults(func=kernelbench_score)

    mle = benchmarks.add_parser("mlebench").add_subparsers(dest="command", required=True)
    download = mle.add_parser("download")
    download.add_argument("--competitions", required=True)
    download.add_argument("--data-dir", default="data")
    download.set_defaults(func=mlebench_download)
    prepare = mle.add_parser("prepare")
    prepare.add_argument("--competitions", required=True)
    prepare.add_argument("--data-dir", default="data")
    prepare.add_argument("--force", action="store_true")
    prepare.set_defaults(func=mlebench_prepare)
    mrun = mle.add_parser("run")
    mrun.add_argument("--config", required=True)
    mrun.add_argument("--competitions", required=True)
    mrun.add_argument("--iterations", type=_positive_int)
    mrun.add_argument("--no-seed", action="store_true")
    mrun.add_argument("--seed-set", default="default", help="custom seed directory with <competition ID>/solution.py")
    mrun.add_argument("--data-dir", default="data")
    mrun.add_argument("--run-timeout", type=_non_negative_int, default=3600)
    mrun.add_argument("--solution-gpus")
    mrun.add_argument("--sandbox", type=_on_off, default=True)
    mrun.add_argument("--out", type=Path, required=True)
    mrun.set_defaults(func=mlebench_run)
    mscore = mle.add_parser("score")
    mscore.add_argument("run_dirs", nargs="+")
    mscore.add_argument("--every", type=_positive_int, default=5, help="iterations between scores (default: 5, always include the last iteration)")
    mscore.add_argument("--competitions")
    mscore.add_argument("--json", action="store_true")
    mscore.set_defaults(func=mlebench_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
