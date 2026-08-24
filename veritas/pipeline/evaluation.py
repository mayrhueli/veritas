from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from veritas.pipeline.benchmark import CSV_FIELDNAMES


# ── CSV I/O ────────────────────────────────────────────────────────────────────

def write_csv(rows: list[dict], path: str | Path) -> None:
    """
    Write benchmark rows to a CSV using the static fieldnames from CLAUDE.md.
    Missing fields are filled with -1 / empty string as appropriate.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            # Ensure all static fields are present.
            complete = {k: row.get(k, -1) for k in CSV_FIELDNAMES}
            writer.writerow(complete)


def append_csv(rows: list[dict], path: str | Path) -> None:
    """Append benchmark rows to CSV, writing the header only if the file is new/empty.

    Used to write results incrementally (e.g. per dataset in a `--dataset all`
    run) so a later failure doesn't lose rows already written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for row in rows:
            complete = {k: row.get(k, -1) for k in CSV_FIELDNAMES}
            writer.writerow(complete)


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            row["sr_fit_idx"] = int(row["sr_fit_idx"])
            row["llm_run_idx"] = int(row["llm_run_idx"])
            row["sr_seed"] = int(row["sr_seed"])
            row["sr_r2_test"] = _safe_float(row["sr_r2_test"])
            row["sr_complexity"] = int(row["sr_complexity"])
            row["c_star"] = int(row["c_star"])
            row["converged"] = row["converged"].lower() in ("true", "1", "yes")
            row["latency_s"] = _safe_float(row["latency_s"])
            for i in range(5):
                row[f"delta_c{i}"] = _safe_float(row[f"delta_c{i}"])
            rows.append(row)
    return rows


def _safe_float(val) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


# ── Summary metrics ────────────────────────────────────────────────────────────

def compute_metrics(rows: list[dict]) -> dict:
    """
    Compute per-dataset summary statistics:
      - convergence_rate
      - mean / median c_star (converged runs only)
      - mean latency_s
      - mean r2_test
    """
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)

    results = {}
    for dataset, dataset_rows in by_dataset.items():
        converged = [r for r in dataset_rows if r["converged"]]
        c_stars = [r["c_star"] for r in converged if r["c_star"] >= 0]
        latencies = [r["latency_s"] for r in dataset_rows if not math.isnan(r["latency_s"])]
        r2s = [r["sr_r2_test"] for r in dataset_rows if not math.isnan(r["sr_r2_test"])]

        results[dataset] = {
            "n_runs": len(dataset_rows),
            "n_converged": len(converged),
            "convergence_rate": len(converged) / len(dataset_rows) if dataset_rows else 0.0,
            "c_star_mean": float(np.mean(c_stars)) if c_stars else float("nan"),
            "c_star_median": float(np.median(c_stars)) if c_stars else float("nan"),
            "c_star_std": float(np.std(c_stars)) if c_stars else float("nan"),
            "latency_mean_s": float(np.mean(latencies)) if latencies else float("nan"),
            "r2_test_mean": float(np.mean(r2s)) if r2s else float("nan"),
        }

    return results


# ── Variance decomposition ─────────────────────────────────────────────────────

def variance_decomposition(rows: list[dict]) -> dict:
    """
    Decompose total c_star variance into SR variance vs LLM variance per dataset.

    Model:  c_star = mu + alpha_fit + beta_run + epsilon
    SR variance  = Var(alpha_fit)  — variability across SR fits
    LLM variance = Var(beta_run)   — variability across LLM runs within a fit

    Returns dict[dataset -> {"sr_var": float, "llm_var": float, "total_var": float}]
    """
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["converged"] and row["c_star"] >= 0:
            by_dataset[row["dataset"]].append(row)

    results = {}
    for dataset, dataset_rows in by_dataset.items():
        # Group by sr_fit_idx.
        by_fit: dict[int, list[float]] = defaultdict(list)
        for row in dataset_rows:
            by_fit[row["sr_fit_idx"]].append(float(row["c_star"]))

        all_values = [v for vs in by_fit.values() for v in vs]
        if len(all_values) < 2:
            results[dataset] = {"sr_var": float("nan"), "llm_var": float("nan"), "total_var": float("nan")}
            continue

        total_var = float(np.var(all_values, ddof=1))

        # SR variance: variance of per-fit means.
        fit_means = [float(np.mean(vs)) for vs in by_fit.values() if vs]
        sr_var = float(np.var(fit_means, ddof=1)) if len(fit_means) > 1 else 0.0

        # LLM variance: mean within-fit variance.
        within_vars = [
            float(np.var(vs, ddof=1)) for vs in by_fit.values() if len(vs) > 1
        ]
        llm_var = float(np.mean(within_vars)) if within_vars else 0.0

        results[dataset] = {
            "sr_var": sr_var,
            "llm_var": llm_var,
            "total_var": total_var,
        }

    return results