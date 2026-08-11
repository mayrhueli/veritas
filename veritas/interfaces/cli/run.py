"""
CLI entry point: python -m veritas  or  veritas (after pip install -e '.[local]')

Subcommands:
  veritas explain    --dataset <name> [--instance <idx>] [--config <yaml>]
  veritas benchmark  --dataset <name> [--sr-fits N] [--llm-runs N] [--csv <path>]
  veritas sweep      [--settings <yaml>] [--csv-path <path>] [--output <path>]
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
    from symex.llm.client import OllamaClient as SymexClient
    from simpactx.llm.client import OllamaClient as SimpactxClient
    from veritas.pipeline.run_instance import Clients
    return Clients(
        explainer=SymexClient("explainer"),
        validator=SymexClient("validator"),
        local=SimpactxClient("local"),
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

    print("\n── SR expression ──────────────────────────────────")
    print(result.sr_expression)
    print(f"\nR²(test)={result.r2_test:.4f}  complexity={result.sr_complexity}")

    print("\n── SR explanation (c*={}) — symex ────────────".format(result.c_star))
    print(result.sr_explanation)
    print(f"converged={result.sr_converged}  latency={result.sr_latency_s:.1f}s")

    print("\n── Top SHAP features ──────────────────────────────")
    top = sorted(result.shap_local.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    for name, val in top:
        print(f"  {name:20s}  {val:+.4f}")

    print("\n── Local explanation — SIMPACT-X ──────────────────────")
    print(result.local_explanation)

    return 0


def cmd_figures(args) -> int:
    import csv
    import math
    from collections import defaultdict
    from veritas.pipeline import figures as fig_mod
    from veritas.pipeline.evaluation import read_csv, variance_decomposition
    from veritas.pipeline.full_benchmark import SIMPACTX_FIELDNAMES

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ── symex figures (from symex benchmark CSV) ──────────────────────────────────────────────
    if args.symex_csv and Path(args.symex_csv).exists():
        print(f"Reading symex data from {args.symex_csv} …")
        rows = read_csv(args.symex_csv)

        path = fig_mod.fig_cumulative_pass_rate(rows, out / "fig_symex_2_pass_rate.png")
        print(f"  Fig symex-2  → {path}")

        path = fig_mod.fig_c_star_boxplot(rows, out / "fig_symex_4_cstar_boxplot.png")
        print(f"  Fig symex-4  → {path}")

        path, r = fig_mod.fig_sr_vs_explanation_complexity(rows, out / "fig_symex_5_sr_complexity.png")
        print(f"  Fig symex-5  → {path}  (Pearson r = {r:.3f})")

        var_dict = variance_decomposition(rows)
        path = fig_mod.fig_variance_decomposition(var_dict, out / "fig_symex_6_variance.png")
        print(f"  Fig symex-6  → {path}")
    else:
        print("No symex CSV found — skipping symex figures.")

    # ── Farrowing complexity sweep (from `veritas sweep` output CSV) ──────────────────────
    if args.sweep_csv and Path(args.sweep_csv).exists():
        print(f"\nReading farrowing sweep data from {args.sweep_csv} …")
        with open(args.sweep_csv, newline="", encoding="utf-8") as f:
            sweep_rows = list(csv.DictReader(f))

        path = fig_mod.fig_accuracy_vs_verifiability(
            sweep_rows, out / "fig_farrowing_accuracy_vs_verifiability.png"
        )
        print(f"  Fig farrowing accuracy-vs-verifiability → {path}")
    else:
        print("No farrowing sweep CSV found — skipping farrowing figure.")

    # ── SIMPACT-X / Nature paper figures (from simpactx eval CSV) ────────────────────
    if args.simpactx_csv and Path(args.simpactx_csv).exists():
        print(f"\nReading SIMPACT-X data from {args.simpactx_csv} …")

        with open(args.simpactx_csv, newline="", encoding="utf-8") as f:
            srows = list(csv.DictReader(f))

        def _f(val):
            try:
                v = float(val)
                return float("nan") if math.isnan(v) else v
            except (TypeError, ValueError):
                return float("nan")

        # MF per dataset (mean composite over all rows per dataset)
        mf_per_dataset: dict[str, list[float]] = defaultdict(list)
        ef_per_dataset: dict[str, list[float]] = defaultdict(list)
        ef_scores, datasets_list = [], []

        for row in srows:
            ds = row["dataset"]
            mf = _f(row.get("mf_composite"))
            ef = _f(row.get("ef_composite"))
            if not math.isnan(mf):
                mf_per_dataset[ds].append(mf)
            if not math.isnan(ef):
                ef_per_dataset[ds].append(ef)
                ef_scores.append(ef)
                datasets_list.append(ds)

        # Fig nature-2: MF bar
        if mf_per_dataset:
            path = fig_mod.fig_mf_bar(mf_per_dataset, out / "fig_nature_2_mf_bar.png")
            print(f"  Fig nature-2 → {path}")

        # Fig nature-5: radar MF vs EF
        mf_mean = {ds: float(sum(v) / len(v)) for ds, v in mf_per_dataset.items()}
        ef_mean = {ds: float(sum(v) / len(v)) for ds, v in ef_per_dataset.items()}
        if len(mf_mean) >= 3:
            path = fig_mod.fig_radar_mf_ef(mf_mean, ef_mean, out / "fig_nature_5_radar.png")
            print(f"  Fig nature-5 → {path}")

        # EF coefficient of variation (paper claim: CV < 0.2)
        if ef_mean:
            cv = fig_mod.ef_coefficient_of_variation(ef_mean)
            print(f"  EF CV = {cv:.3f}  (paper target: < 0.2)")

        # Fig nature-3: EF vs human — only if human CSV provided
        if args.human_csv and Path(args.human_csv).exists():
            with open(args.human_csv, newline="", encoding="utf-8") as f:
                hrows = list(csv.DictReader(f))
            h_ef = [_f(r.get("ef_composite")) for r in hrows]
            h_human = [_f(r.get("human_rating")) for r in hrows]
            h_ds = [r.get("dataset", "") for r in hrows]
            path, r = fig_mod.fig_ef_vs_human(h_ef, h_human, h_ds,
                                               out / "fig_nature_3_ef_vs_human.png")
            print(f"  Fig nature-3 → {path}  (Pearson r = {r:.3f})")
        else:
            print("  Fig nature-3 skipped — no --human-csv provided "
                  "(requires manual human rating study).")
    else:
        print("No SIMPACT-X CSV found — skipping Nature paper figures.")

    print(f"\nAll figures written to {out}/")
    return 0


def cmd_benchmark_full(args) -> int:
    _require_local()
    from symex.sr.dataset_spec import get_spec, load_dataset_specs
    from veritas.pipeline.full_benchmark import (
        FullBenchmarkConfig,
        SIMPACTX_FIELDNAMES,
        SYMEX_FIELDNAMES,
        run_full_benchmark,
        write_csv,
    )

    if args.dataset == "all":
        specs = load_dataset_specs(args.config)
    else:
        specs = [get_spec(args.dataset, args.config)]

    clients = _build_clients()
    config = FullBenchmarkConfig(
        n_sr_fits=args.sr_fits,
        n_llm_runs=args.llm_runs,
        n_instances=args.n_instances,
        n_iterations=args.iterations,
        backend=args.backend,
    )

    all_symex: list[dict] = []
    all_simpactx: list[dict] = []

    for spec in specs:
        print(f"\nBenchmarking '{spec.name}' "
              f"({args.sr_fits} SR fits × {args.llm_runs} LLM runs × {args.n_instances} instances) …")
        symex_rows, simpactx_rows = run_full_benchmark(spec, clients, config)
        all_symex.extend(symex_rows)
        all_simpactx.extend(simpactx_rows)
        ef_vals = [r["ef_composite"] for r in simpactx_rows
                   if str(r["ef_composite"]) not in ("nan", "")]
        if ef_vals:
            print(f"  EF composite: mean={sum(ef_vals)/len(ef_vals):.3f}  n={len(ef_vals)}")

    symex_path = Path(args.symex_csv)
    simpactx_path = Path(args.simpactx_csv)
    write_csv(all_symex, SYMEX_FIELDNAMES, symex_path)
    write_csv(all_simpactx, SIMPACTX_FIELDNAMES, simpactx_path)
    print(f"\nsymex results    → {symex_path}  ({len(all_symex)} rows)")
    print(f"SIMPACT-X results → {simpactx_path}  ({len(all_simpactx)} rows)")
    return 0


def cmd_evaluate_simpactx(args) -> int:
    _require_local()
    from symex.sr.dataset_spec import get_spec, load_dataset_specs
    from veritas.pipeline.simpactx_eval import (
        SimpactxEvalConfig,
        run_simpactx_evaluation,
        write_simpactx_csv,
    )

    if args.dataset == "all":
        specs = load_dataset_specs(args.config)
    else:
        specs = [get_spec(args.dataset, args.config)]

    clients = _build_clients()
    config = SimpactxEvalConfig(
        n_instances=args.n_instances,
        n_iterations=args.iterations,
        backend=args.backend,
    )

    all_rows: list[dict] = []
    for spec in specs:
        print(f"\nEvaluating SIMPACT-X for '{spec.name}' ({args.n_instances} instances) …")
        rows = run_simpactx_evaluation(spec, clients, config)
        all_rows.extend(rows)
        ef_vals = [r["ef_composite"] for r in rows if r["ef_composite"] == r["ef_composite"]]
        if ef_vals:
            print(f"  EF composite: mean={sum(ef_vals)/len(ef_vals):.3f}  n={len(ef_vals)}")

    output = Path(args.csv)
    write_simpactx_csv(all_rows, output)
    print(f"\nResults written to {output}  ({len(all_rows)} rows total)")
    return 0


def cmd_sweep(args) -> int:
    _require_local()
    from veritas.pipeline.farrowing import FarrowingSettings, run_farrowing_sweep

    settings = FarrowingSettings.from_yaml(args.settings)
    if args.csv_path:
        settings.data.csv_path = args.csv_path
    if args.source:
        settings.data.source = args.source

    clients = _build_clients()

    print(f"Running farrowing complexity sweep (source={settings.data.source}) …")
    print(f"  maxsize values : {settings.sweep.maxsize_values}")
    print(f"  SR fits / LLM runs : {settings.sweep.n_sr_fits} / {settings.sweep.n_llm_runs}")
    if args.output:
        print(f"  output CSV     : {args.output}")

    rows = run_farrowing_sweep(
        settings=settings,
        clients=clients,
        output_csv=args.output,
    )
    print(f"\nDone — {len(rows)} rows total.")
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

    # ── health ──────────────────────────────────────────────────────────────────────────────
    sub.add_parser("health", help="Check all LLM containers")

    # ── sweep ──────────────────────────────────────────────────────────────────────────────
    sweep = sub.add_parser("sweep", help="Farrowing complexity sweep (accuracy vs. verifiability)")
    sweep.add_argument(
        "--settings", type=Path,
        default=_REPO_ROOT / "config" / "farrowing_settings.yaml",
        help="Path to farrowing_settings.yaml (default: config/farrowing_settings.yaml)",
    )
    sweep.add_argument(
        "--csv-path", default=None,
        help="Override data.csv_path from settings (preprocessed mode)",
    )
    sweep.add_argument(
        "--source", choices=["preprocessed", "raw"], default=None,
        help="Override data.source from settings",
    )
    sweep.add_argument(
        "--output", default="data/results/farrowing_sweep.csv",
        help="Output CSV path (default: data/results/farrowing_sweep.csv)",
    )

    # ── explain ─────────────────────────────────────────────────────────────────────────────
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

    # ── benchmark ───────────────────────────────────────────────────────────────────────────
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

    # ── figures ──────────────────────────────────────────────────────────────────────────
    figs = sub.add_parser("figures", help="Generate all paper figures from benchmark CSVs")
    figs.add_argument("--symex-csv", default="data/results/symex_benchmark.csv",
                      help="symex benchmark CSV (from benchmark or benchmark-full)")
    figs.add_argument("--simpactx-csv", default="data/results/simpactx_eval.csv",
                      help="SIMPACT-X evaluation CSV (from benchmark-full or evaluate-simpactx)")
    figs.add_argument("--human-csv", default=None,
                      help="Optional CSV with human ratings for Fig nature-3 "
                           "(columns: dataset, ef_composite, human_rating)")
    figs.add_argument("--sweep-csv", default="data/results/farrowing_sweep.csv",
                      help="Farrowing complexity sweep CSV (from `veritas sweep`)")
    figs.add_argument("--out", default="data/figures",
                      help="Output directory for PNG files (default: data/figures)")

    # ── benchmark-full ─────────────────────────────────────────────────────────────────────────
    benchfull = sub.add_parser(
        "benchmark-full",
        help="Combined symex + SIMPACT-X benchmark — one SR fit feeds both evaluations",
    )
    benchfull.add_argument("--dataset", default="all")
    benchfull.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    benchfull.add_argument("--sr-fits", type=int, default=10)
    benchfull.add_argument("--llm-runs", type=int, default=5)
    benchfull.add_argument("--n-instances", type=int, default=20,
                           help="SIMPACT-X test instances per SR fit (default: 20)")
    benchfull.add_argument("--iterations", type=int, default=40)
    benchfull.add_argument("--symex-csv", default="data/results/symex_benchmark.csv")
    benchfull.add_argument("--simpactx-csv", default="data/results/simpactx_eval.csv")
    benchfull.add_argument("--backend", choices=["pysr", "operon"], default="pysr")

    # ── evaluate-simpactx ─────────────────────────────────────────────────────────────────────────
    evalsimpactx = sub.add_parser(
        "evaluate-simpactx",
        help="Run full pipeline over N instances per dataset — collects EF and MF metrics",
    )
    evalsimpactx.add_argument("--dataset", default="all", help="Dataset name or 'all'")
    evalsimpactx.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    evalsimpactx.add_argument("--n-instances", type=int, default=20,
                              help="Test instances per dataset (default: 20)")
    evalsimpactx.add_argument("--iterations", type=int, default=40)
    evalsimpactx.add_argument("--csv", default="data/results/simpactx_eval.csv")
    evalsimpactx.add_argument(
        "--backend", choices=["pysr", "operon"], default="pysr",
    )

    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "health": cmd_health,
        "explain": cmd_explain,
        "sweep": cmd_sweep,
        "benchmark": cmd_benchmark,
        "benchmark-full": cmd_benchmark_full,
        "evaluate-simpactx": cmd_evaluate_simpactx,
        "figures": cmd_figures,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()