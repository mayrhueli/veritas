"""
CLI entry point: python -m veritas  or  veritas (after pip install -e '.[local]')

Subcommands:
  veritas explain    --dataset <name> [--instance <idx>] [--config <yaml>]
  veritas benchmark  --dataset <name> [--sr-fits N] [--llm-runs N] [--csv <path>]
  veritas sweep      [--settings <yaml>] [--csv-path <path>] [--output <path>]
  veritas run-all    sweep -> benchmark-full (all datasets) -> figures, one call
  veritas ablation   ablation study (paper Table 4): results + summary + LaTeX table + figures
  veritas survey       build a human-eval survey from the best-performing fits, per dataset
  veritas survey-merge merge collected ratings into the human_csv `veritas figures` needs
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

    from veritas.http_clients import SimpactxClient
    simpactx_client = SimpactxClient()
    simpactx_ok = simpactx_client.health()
    status = "ok" if simpactx_ok else "UNREACHABLE"
    print(f"  simpactx-api ({simpactx_client.base_url}): {status}"
          + ("" if simpactx_ok else "  — needed by `veritas ablation`"))
    all_ok = all_ok and simpactx_ok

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
        SIMPACTX_FIELDNAMES,
        SYMEX_FIELDNAMES,
        FullBenchmarkConfig,
        append_csv,
        run_full_benchmark,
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

    symex_path = Path(args.symex_csv)
    simpactx_path = Path(args.simpactx_csv)
    # Start each invocation from a clean file; results are appended per-dataset below.
    symex_path.unlink(missing_ok=True)
    simpactx_path.unlink(missing_ok=True)

    n_symex = n_simpactx = 0
    failed: list[str] = []

    for spec in specs:
        print(f"\nBenchmarking '{spec.name}' "
              f"({args.sr_fits} SR fits × {args.llm_runs} LLM runs × {args.n_instances} instances) …")
        try:
            symex_rows, simpactx_rows = run_full_benchmark(spec, clients, config)
        except Exception as exc:
            print(f"  '{spec.name}' failed — skipping: {exc}")
            failed.append(spec.name)
            continue

        append_csv(symex_rows, SYMEX_FIELDNAMES, symex_path)
        append_csv(simpactx_rows, SIMPACTX_FIELDNAMES, simpactx_path)
        n_symex += len(symex_rows)
        n_simpactx += len(simpactx_rows)

        ef_vals = [r["ef_composite"] for r in simpactx_rows
                   if str(r["ef_composite"]) not in ("nan", "")]
        if ef_vals:
            print(f"  EF composite: mean={sum(ef_vals)/len(ef_vals):.3f}  n={len(ef_vals)}")

    print(f"\nsymex results    → {symex_path}  ({n_symex} rows)")
    print(f"SIMPACT-X results → {simpactx_path}  ({n_simpactx} rows)")
    if failed:
        print(f"\n{len(failed)} dataset(s) failed and were skipped: {failed}")
        return 1
    return 0


def cmd_evaluate_simpactx(args) -> int:
    _require_local()
    from symex.sr.dataset_spec import get_spec, load_dataset_specs
    from veritas.pipeline.simpactx_eval import (
        SimpactxEvalConfig,
        append_simpactx_csv,
        run_simpactx_evaluation,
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

    output = Path(args.csv)
    output.unlink(missing_ok=True)  # start each invocation from a clean file

    n_rows = 0
    failed: list[str] = []
    for spec in specs:
        print(f"\nEvaluating SIMPACT-X for '{spec.name}' ({args.n_instances} instances) …")
        try:
            rows = run_simpactx_evaluation(spec, clients, config)
        except Exception as exc:
            print(f"  '{spec.name}' failed — skipping: {exc}")
            failed.append(spec.name)
            continue

        append_simpactx_csv(rows, output)
        n_rows += len(rows)
        ef_vals = [r["ef_composite"] for r in rows if r["ef_composite"] == r["ef_composite"]]
        if ef_vals:
            print(f"  EF composite: mean={sum(ef_vals)/len(ef_vals):.3f}  n={len(ef_vals)}")

    print(f"\nResults written to {output}  ({n_rows} rows total)")
    if failed:
        print(f"\n{len(failed)} dataset(s) failed and were skipped: {failed}")
        return 1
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
    from veritas.pipeline.evaluation import append_csv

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

    output = Path(args.csv)
    output.unlink(missing_ok=True)  # start each invocation from a clean file

    n_rows = 0
    failed: list[str] = []
    for spec in specs:
        print(f"\nBenchmarking '{spec.name}' …")
        try:
            rows = run_benchmark(spec, clients, config)
        except Exception as exc:
            print(f"  '{spec.name}' failed — skipping: {exc}")
            failed.append(spec.name)
            continue

        append_csv(rows, output)
        n_rows += len(rows)
        print(f"  Done: {len(rows)} rows")

    print(f"\nResults written to {output}  ({n_rows} rows total)")
    if failed:
        print(f"\n{len(failed)} dataset(s) failed and were skipped: {failed}")
        return 1
    return 0


def cmd_survey(args) -> int:
    """Build a human-evaluation survey (paper: Fig nature-3, EF vs. human
    rating) from the best-performing fits VERITAS produces: run the full
    pipeline for several instances per dataset, keep the ones where both the
    global and local explanation loops converged with no error, rank by EF
    composite, and export the top --n-per-dataset per dataset as a survey
    (neutral CSV + Qualtrics Advanced Format + a Google Forms builder script).
    """
    _require_local()
    from symex.sr.dataset_spec import get_spec, load_dataset_specs
    from veritas.pipeline import human_survey as hs

    if args.dataset == "all":
        specs = load_dataset_specs(args.config)
    else:
        specs = [get_spec(args.dataset, args.config)]

    clients = _build_clients()
    config = hs.SurveyCandidateConfig(
        n_sr_fits=args.sr_fits, n_instances=args.n_instances,
        n_iterations=args.iterations, backend=args.backend,
    )

    candidates_csv = Path(args.candidates_csv)
    candidates_csv.unlink(missing_ok=True)  # start each invocation from a clean file

    all_rows: list[dict] = []
    failed: list[str] = []
    for spec in specs:
        print(f"\nGenerating survey candidates for '{spec.name}' "
              f"({args.sr_fits} SR fit(s) x {args.n_instances} instance(s)) …")
        try:
            rows = hs.run_survey_candidates(spec, clients, config)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"  '{spec.name}' failed — skipping: {error}")
            failed.append(spec.name)
            continue

        hs.append_candidates_csv(rows, candidates_csv)
        all_rows.extend(rows)
        n_errors = sum(1 for r in rows if r.get("error_message"))
        print(f"  → {len(rows)} row(s) written to {candidates_csv}"
              f"{f'  ({n_errors} with an error)' if n_errors else ''}")

    print(f"\nCandidate results → {candidates_csv}  ({len(all_rows)} rows total)")

    items = hs.select_survey_items(all_rows, n_per_dataset=args.n_per_dataset)
    if not items:
        print(
            "\nNo well-performing instances were found (need sr_converged=True, "
            "local_converged=True, no error, and a finite ef_composite) — no "
            "survey was written.",
            file=sys.stderr,
        )
        return 1
    print(f"Selected {len(items)} survey item(s) across "
          f"{len({i.dataset for i in items})} dataset(s).")

    survey_csv = hs.write_survey_csv(items, args.survey_csv)
    print(f"Survey CSV (source of truth) → {survey_csv}")

    preview = hs.write_survey_text_preview(items, args.preview)
    print(f"Text preview               → {preview}")

    qualtrics_path = hs.write_qualtrics_advanced_format(items, args.qualtrics)
    print(f"Qualtrics Advanced Format   → {qualtrics_path}")

    gform_path = hs.write_google_forms_script(items, args.gform_script)
    print(f"Google Forms builder script → {gform_path}")

    if failed:
        print(f"\n{len(failed)} dataset(s) failed entirely and were skipped: {failed}")
        return 1
    return 0


def cmd_survey_merge(args) -> int:
    """Join collected ratings back onto the exported survey items by item_id
    and write the `dataset, ef_composite, human_rating` CSV that
    `veritas figures --human-csv` needs for Fig nature-3."""
    from veritas.pipeline import human_survey as hs

    items = hs.read_survey_csv(args.items_csv)
    rows = hs.merge_survey_responses(
        items, args.responses_csv,
        item_id_col=args.item_id_col, rating_col=args.rating_col,
    )
    if not rows:
        print(
            "ERROR: no response rows matched a survey item_id — check "
            f"--item-id-col (default 'item_id') and --rating-col (default "
            f"'rating') against {args.responses_csv}'s actual column names.",
            file=sys.stderr,
        )
        return 1

    out_path = hs.write_human_ratings_csv(rows, args.out)
    print(f"{len(rows)} rating(s) merged → {out_path}")
    print(f"Use it with: veritas figures --human-csv {out_path} ...")
    return 0


def cmd_run_all(args) -> int:
    """Chain sweep -> benchmark-full (all datasets) -> figures in one invocation.

    Each stage runs to completion (and writes whatever it can) even if an
    earlier stage reported failures — a bad dataset in stage 2 shouldn't
    stop figures from being generated for everything that did succeed.
    Returns non-zero if any stage reported a failure, but only after all
    stages have run.
    """
    _require_local()
    overall_rc = 0

    if not args.skip_sweep:
        print("=" * 70)
        print("STAGE 1/3: Farrowing complexity sweep")
        print("=" * 70)
        sweep_args = argparse.Namespace(
            settings=args.farrowing_settings, csv_path=None, source=None,
            output=args.sweep_csv,
        )
        rc = cmd_sweep(sweep_args)
        overall_rc = overall_rc or rc
        if rc != 0:
            print("Sweep reported a failure — continuing to stage 2.")
    else:
        print("Skipping stage 1 (sweep) — --skip-sweep set.")

    if not args.skip_benchmark:
        print("\n" + "=" * 70)
        print("STAGE 2/3: Combined symex + SIMPACT-X benchmark (all datasets)")
        print("=" * 70)
        bench_args = argparse.Namespace(
            dataset="all", config=args.config,
            sr_fits=args.sr_fits, llm_runs=args.llm_runs,
            n_instances=args.n_instances, iterations=args.iterations,
            symex_csv=args.symex_csv, simpactx_csv=args.simpactx_csv,
            backend=args.backend,
        )
        rc = cmd_benchmark_full(bench_args)
        overall_rc = overall_rc or rc
        if rc != 0:
            print("benchmark-full reported failures — continuing to figures "
                  "with whatever results were written.")
    else:
        print("\nSkipping stage 2 (benchmark-full) — --skip-benchmark set.")

    print("\n" + "=" * 70)
    print("STAGE 3/3: Figures")
    print("=" * 70)
    fig_args = argparse.Namespace(
        symex_csv=args.symex_csv, simpactx_csv=args.simpactx_csv,
        human_csv=args.human_csv, sweep_csv=args.sweep_csv, out=args.out,
    )
    rc = cmd_figures(fig_args)
    overall_rc = overall_rc or rc

    return overall_rc


def cmd_ablation(args) -> int:
    """Run the ablation study (paper Table 4) end to end and export
    everything needed for the paper in one call: raw CSV, per-condition
    summary CSV, a ready-to-\\input{} LaTeX table, and figures.

    Requires the simpactx-api HTTP service to be reachable (SIMPACTX_API_URL,
    default http://simpactx-api:8001) — unlike the other benchmark commands,
    which only need the Ollama LLM containers, the ablation study drives
    SHAP/prototypes/explain/EF through that service (see ablation.py).
    """
    _require_local()
    from symex.sr.dataset_spec import get_spec, load_dataset_specs
    from veritas.http_clients import SimpactxClient
    from veritas.pipeline import ablation as ab
    from veritas.pipeline import figures as fig_mod

    simpactx_client = SimpactxClient()
    if not simpactx_client.health():
        print(
            f"ERROR: simpactx-api not reachable at {simpactx_client.base_url}.\n"
            "The ablation study needs the simpactx-api HTTP service running "
            "(separate from the Ollama LLM containers) — set SIMPACTX_API_URL "
            "if it's not at the default address.",
            file=sys.stderr,
        )
        return 1

    if args.dataset == "all":
        specs = load_dataset_specs(args.config)
    else:
        specs = [get_spec(args.dataset, args.config)]

    if args.conditions:
        conditions = [ab.AblationCondition(c.strip()) for c in args.conditions.split(",")]
    else:
        conditions = None

    symex_clients = _build_clients()
    config = ab.AblationRunConfig(
        n_sr_fits=args.sr_fits, n_instances=args.n_instances, n_repeats=args.n_repeats,
        n_iterations=args.iterations, backend=args.backend, conditions=conditions,
    )

    output_csv = Path(args.csv)
    output_csv.unlink(missing_ok=True)  # start each invocation from a clean file

    all_rows: list[dict] = []
    failed: list[str] = []
    for spec in specs:
        print(f"\nAblation study for '{spec.name}' "
              f"({args.sr_fits} SR fit(s) x {args.n_instances} instance(s) x "
              f"{args.n_repeats} repeat(s)) …")
        try:
            rows = ab.run_dataset_ablation(spec, symex_clients, simpactx_client, config)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"  '{spec.name}' failed — skipping: {error}")
            failed.append(spec.name)
            continue

        ab.append_ablation_csv(rows, output_csv)
        all_rows.extend(rows)
        n_errors = sum(1 for r in rows if r.get("error_message"))
        print(f"  → {len(rows)} row(s) written to {output_csv}"
              f"{f'  ({n_errors} with an error)' if n_errors else ''}")

    print(f"\nAblation results → {output_csv}  ({len(all_rows)} rows total)")

    summary = ab.summarize_ablation(all_rows)
    summary_csv = Path(args.summary_csv)
    ab.write_ablation_summary_csv(summary, summary_csv)
    print(f"Summary          → {summary_csv}")

    latex_path = Path(args.latex)
    ab.write_ablation_latex_table(summary, latex_path)
    print(f"LaTeX table      → {latex_path}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_path = fig_mod.fig_ablation_ef_by_condition(all_rows, out / "fig_ablation_ef_by_condition.png")
    print(f"Figure           → {fig_path}")
    bridge_fig_path = fig_mod.fig_bridge_effect(all_rows, out / "fig_ablation_bridge_effect.png")
    print(f"Figure           → {bridge_fig_path}")

    bp = summary.get("_bridge_paired")
    if bp and bp.get("n_pairs"):
        print(f"\nPaired FULL vs NO_BRIDGE: n={bp['n_pairs']}, "
              f"mean delta EF={bp['delta_ef_mean']:.3f}, p={bp['p_value']:.4f}")

    n_errors_total = sum(1 for r in all_rows if r.get("error_message"))
    if n_errors_total:
        print(f"\n{n_errors_total} row(s) recorded an error — see the error_message "
              f"column in {output_csv}.")
    if failed:
        print(f"\n{len(failed)} dataset(s) failed entirely and were skipped: {failed}")
    if failed or n_errors_total:
        return 1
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

    # ── run-all ───────────────────────────────────────────────────────────────────────────────
    runall = sub.add_parser(
        "run-all",
        help="Chain sweep -> benchmark-full (all datasets) -> figures in one invocation",
    )
    runall.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="dataset_specs.yaml (for benchmark-full)")
    runall.add_argument("--farrowing-settings", type=Path,
                        default=_REPO_ROOT / "config" / "farrowing_settings.yaml",
                        help="farrowing_settings.yaml (for the sweep stage)")
    runall.add_argument("--sr-fits", type=int, default=10)
    runall.add_argument("--llm-runs", type=int, default=5)
    runall.add_argument("--n-instances", type=int, default=20,
                        help="SIMPACT-X test instances per SR fit (default: 20)")
    runall.add_argument("--iterations", type=int, default=40)
    runall.add_argument("--backend", choices=["pysr", "operon"], default="pysr")
    runall.add_argument("--sweep-csv", default="data/results/farrowing_sweep.csv")
    runall.add_argument("--symex-csv", default="data/results/symex_benchmark.csv")
    runall.add_argument("--simpactx-csv", default="data/results/simpactx_eval.csv")
    runall.add_argument("--human-csv", default=None)
    runall.add_argument("--out", default="data/figures",
                        help="Output directory for PNG files (default: data/figures)")
    runall.add_argument("--skip-sweep", action="store_true",
                        help="Skip stage 1 (farrowing complexity sweep)")
    runall.add_argument("--skip-benchmark", action="store_true",
                        help="Skip stage 2 (benchmark-full over all datasets)")

    # ── survey ───────────────────────────────────────────────────────────────────────────────
    survey = sub.add_parser(
        "survey",
        help="Build a human-evaluation survey (formula + explanation + prediction) "
             "from the best-performing fits, per dataset",
    )
    survey.add_argument("--dataset", default="all", help="Dataset name or 'all'")
    survey.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    survey.add_argument("--sr-fits", type=int, default=1,
                        help="SR fits per dataset (default: 1)")
    survey.add_argument("--n-instances", type=int, default=10,
                        help="Candidate test instances per SR fit (default: 10)")
    survey.add_argument("--n-per-dataset", type=int, default=3,
                        help="Top-EF instances kept per dataset after selection (default: 3)")
    survey.add_argument("--iterations", type=int, default=40)
    survey.add_argument("--backend", choices=["pysr", "operon"], default="pysr")
    survey.add_argument("--candidates-csv", default="data/results/survey_candidates.csv",
                        help="All generated candidates, before selection (for reuse/debugging)")
    survey.add_argument("--survey-csv", default="data/results/survey.csv",
                        help="Selected items — the survey source of truth")
    survey.add_argument("--preview", default="data/results/survey_preview.txt",
                        help="Plain-text preview of what a rater would see")
    survey.add_argument("--qualtrics", default="data/results/survey_qualtrics.txt",
                        help="Qualtrics Advanced Format import file")
    survey.add_argument("--gform-script", default="data/results/survey_google_form.gs",
                        help="Google Apps Script that builds a Google Form")

    # ── survey-merge ─────────────────────────────────────────────────────────────────────────
    survey_merge = sub.add_parser(
        "survey-merge",
        help="Merge collected survey ratings back into the human_csv `veritas figures "
             "--human-csv` needs (Fig nature-3, EF vs. human rating)",
    )
    survey_merge.add_argument("--items-csv", default="data/results/survey.csv",
                              help="The survey CSV written by `veritas survey`")
    survey_merge.add_argument("--responses-csv", required=True,
                              help="Exported ratings, with an item_id column and a rating column")
    survey_merge.add_argument("--item-id-col", default="item_id")
    survey_merge.add_argument("--rating-col", default="rating")
    survey_merge.add_argument("--out", default="data/results/human_ratings.csv",
                              help="Output human_csv (dataset, ef_composite, human_rating)")

    # ── ablation ─────────────────────────────────────────────────────────────────────────────
    ablation = sub.add_parser(
        "ablation",
        help="Run the ablation study (paper Table 4) and export results + figures for the paper",
    )
    ablation.add_argument("--dataset", default="all", help="Dataset name or 'all'")
    ablation.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ablation.add_argument("--sr-fits", type=int, default=1,
                          help="SR fits per dataset (default: 1)")
    ablation.add_argument("--n-instances", type=int, default=10,
                          help="Test instances per SR fit (default: 10)")
    ablation.add_argument("--n-repeats", type=int, default=5,
                          help="Repeats per (instance, condition) pair (default: 5)")
    ablation.add_argument("--iterations", type=int, default=40)
    ablation.add_argument("--backend", choices=["pysr", "operon"], default="pysr")
    ablation.add_argument(
        "--conditions", default=None,
        help="Comma-separated subset of full,no_validator,single_pass,no_bridge "
             "(default: all four)",
    )
    ablation.add_argument("--csv", default="data/results/ablation.csv",
                          help="Raw per-row results CSV")
    ablation.add_argument("--summary-csv", default="data/results/ablation_summary.csv",
                          help="Per (dataset, condition) EF mean/std/delta CSV")
    ablation.add_argument("--latex", default="data/results/ablation_table.tex",
                          help="Ready-to-\\input{} LaTeX table (paper Table 4)")
    ablation.add_argument("--out", default="data/figures",
                          help="Output directory for PNG files (default: data/figures)")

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
        "run-all": cmd_run_all,
        "ablation": cmd_ablation,
        "survey": cmd_survey,
        "survey-merge": cmd_survey_merge,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    sys.exit(handler(args))


if __name__ == "__main__":
    main()