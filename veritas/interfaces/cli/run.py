"""
CLI entry point: python -m veritas  or  veritas (after pip install -e '.[local]')

Subcommands:
  veritas explain    --dataset <name> [--instance <idx>] [--config <yaml>]
  veritas benchmark  --dataset <name> [--sr-fits N] [--llm-runs N] [--csv <path>]
  veritas health     (check all LLM containers)

Requires the [local] extra:
  pip install -e 'veritas/.[local]'
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Config lives at <veritas-repo-root>/config/dataset_specs.yaml.
# Resolve relative to this file so the CLI works from any working directory.
# File is at veritas/veritas/interfaces/cli/run.py → parents[3] = veritas/
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = _REPO_ROOT / "config" / "dataset_specs.yaml"
DEFAULT_OUTPUT = Path("data/results/benchmark.csv")


def _require_local() -> None:
    """Raise a clear error when the [local] extra is not installed."""
    try:
        import symex  # noqa: F401
        import simpactx  # noqa: F401
    except ImportError:
        print(
            "ERROR: The veritas CLI requires the [local] extra.\n"
            "Install it with:  pip install -e 'veritas/.[local]'\n"
            "(This installs symex and simpactx as Python packages in the same env.)",
            file=sys.stderr,
        )
        sys.exit(1)


def _build_clients():
    from symex.llm.client import OllamaClient
    from veritas.pipeline.run_instance import Clients
    return Clients(
        explainer=OllamaClient("explainer"),
        validator=OllamaClient("validator"),
        local=OllamaClient("local"),
    )


def cmd_health(_args) -> int:
    _require_local()
    from symex.llm.health import check_all
    print("Checking LLM containers …")
    results = check_all(exit_on_failure=False)
    all_ok = all(results.values())
    return 0 if all_ok else 1


def cmd_explain(args) -> int:
    _require_local()
    from symex.sr.dataset_spec import get_spec
    from veritas.pipeline.run_instance import run_instance_from_spec

    spec = get_spec(args.dataset, args.config)
    clients = _build_clients()

    print(f"Running VERITAS pipeline for dataset '{spec.name}', instance {args.instance} …")
    result = run_instance_from_spec(
        spec=spec,
        instance_idx=args.instance,
        clients=clients,
        sr_seed=args.seed,
        n_iterations=args.iterations,
        backend=args.backend,
    )

    print("\n── SR expression ──────────────────────────────")
    print(result.sr_expression)
    print(f"\nR²(test)={result.r2_test:.4f}  complexity={result.sr_complexity}")

    print("\n── SR explanation (c*={}) — symex ────────────".format(result.c_star))
    print(result.sr_explanation)
    print(f"converged={result.sr_converged}  latency={result.sr_latency_s:.1f}s")

    print("\n── Top SHAP features ──────────────────────────")
    top = sorted(result.shap_local.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    for name, val in top:
        print(f"  {name:20s}  {val:+.4f}")

    print("\n── Local explanation — SIMPACT-X ──────────────")
    print(result.local_explanation)

    return 0


def cmd_benchmark(args) -> int:
    _require_local()
    from symex.sr.dataset_spec import get_spec, load_dataset_specs
    from veritas.pipeline.benchmark import BenchmarkConfig, run_benchmark
    from veritas.pipeline.evaluation import write_csv

    if args.dataset == "all":
        specs = load_dataset_specs(args.config)
    else:
        specs = [get_spec(args.dataset, args.config)]

    clients = _build_clients()
    config = BenchmarkConfig(
        n_sr_fits=args.sr_fits,
        n_llm_runs=args.llm_runs,
        n_iterations=args.iterations,
        backend=args.backend,
    )

    all_rows: list[dict] = []
    for spec in specs:
        print(f"\nBenchmarking '{spec.name}' …")
        rows = run_benchmark(spec, clients, config)
        all_rows.extend(rows)
        print(f"  Done: {len(rows)} rows")

    output = Path(args.csv)
    write_csv(all_rows, output)
    print(f"\nResults written to {output}  ({len(all_rows)} rows total)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veritas",
        description="VERITAS — Explainable symbolic regression pipeline (symex + SIMPACT-X)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── health ──────────────────────────────────────────────────────────────────
    sub.add_parser("health", help="Check all LLM containers")

    # ── explain ─────────────────────────────────────────────────────────────────
    explain = sub.add_parser("explain", help="Explain a single instance")
    explain.add_argument("--dataset", required=True, help="Dataset name from config")
    explain.add_argument("--instance", type=int, default=0, help="Instance index in test set")
    explain.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    explain.add_argument("--seed", type=int, default=0, help="SR random seed")
    explain.add_argument("--iterations", type=int, default=40, help="SR iterations")
    explain.add_argument(
        "--backend", choices=["pysr", "operon"], default="pysr",
        help="SR backend (default: pysr)",
    )

    # ── benchmark ───────────────────────────────────────────────────────────────
    bench = sub.add_parser("benchmark", help="Run full n_sr_fits x n_llm_runs grid")
    bench.add_argument("--dataset", default="all", help="Dataset name or 'all'")
    bench.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    bench.add_argument("--sr-fits", type=int, default=10)
    bench.add_argument("--llm-runs", type=int, default=5)
    bench.add_argument("--iterations", type=int, default=40)
    bench.add_argument("--csv", default=str(DEFAULT_OUTPUT))
    bench.add_argument(
        "--backend", choices=["pysr", "operon"], default="pysr",
        help="SR backend (default: pysr)",
    )

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "health": cmd_health,
        "explain": cmd_explain,
        "benchmark": cmd_benchmark,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()
