"""symex benchmark grid (local installation).

Requires: pip install veritas[local]   (pulls in symex + simpactx)

Runs n_sr_fits × n_llm_runs for a single dataset and returns CSV-schema rows.
Only the symex refinement loop (symex) is benchmarked here; see run_instance.py
for the full pipeline including simpactx.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from symex.explanation.refinement_loop import (
        refinement_loop,
        sample_uniform_validation_grid,
    )
    from symex.sr.dataset_spec import DatasetSpec
    from symex.sr.expression import adaptive_tau
    from symex.sr.fitter import SRBackend, fit_sr, load_dataset
except ImportError as _e:
    raise ImportError(
        "veritas[local] requires symex to be installed.\n"
        "Run: pip install 'veritas[local]'\n"
        f"Missing: {_e}"
    ) from _e

from veritas.pipeline.grouped_split import grouped_train_test_split, load_groups
from veritas.pipeline.run_instance import Clients

BASE_SEED = 0


@dataclass
class BenchmarkConfig:
    n_sr_fits: int = 10
    n_llm_runs: int = 5
    n_iterations: int = 40
    test_size: float = 0.2
    data_seed: int = 42
    base_seed: int = BASE_SEED
    backend: SRBackend = "pysr"


def run_benchmark(
    spec: DatasetSpec,
    clients: Clients,
    config: BenchmarkConfig | None = None,
) -> list[dict]:
    """
    Run the n_sr_fits × n_llm_runs benchmark grid for a single dataset.

    Returns a list of row dicts matching the CSV schema defined in CLAUDE.md:
      dataset, sr_fit_idx, llm_run_idx, sr_seed, sr_expression, sr_r2_test,
      sr_complexity, c_star, converged, latency_s,
      delta_c0, delta_c1, delta_c2, delta_c3, delta_c4
    """
    if config is None:
        config = BenchmarkConfig()

    try:
        X, y, feature_names = load_dataset(spec, seed=config.data_seed)
        groups = load_groups(spec)
        X_train, X_test, y_train, y_test = grouped_train_test_split(
            X, y, groups, test_size=config.test_size, seed=config.data_seed
        )
        tau = adaptive_tau(y_train)
        # Paper: 200 uniformly distributed samples from input space (not training rows).
        X_val = sample_uniform_validation_grid(X_train, n=200)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"  Failed to load/split dataset '{spec.name}': {error}")
        return [_failed_row(spec.name, 0, 0, 0, error=error)]

    rows: list[dict] = []

    for fit_idx in range(config.n_sr_fits):
        sr_seed = config.base_seed + fit_idx * 97
        print(f"  SR fit {fit_idx + 1}/{config.n_sr_fits} (seed={sr_seed}) …")

        try:
            sr = fit_sr(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                spec=spec,
                feature_names=feature_names,
                seed=sr_seed,
                n_iterations=config.n_iterations,
                backend=config.backend,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"    SR fit failed: {error}")
            for llm_idx in range(config.n_llm_runs):
                rows.append(_failed_row(spec.name, fit_idx, llm_idx, sr_seed, error=error))
            continue

        for llm_idx in range(config.n_llm_runs):
            print(f"    LLM run {llm_idx + 1}/{config.n_llm_runs} …")
            try:
                result = refinement_loop(
                    sr_result=sr,
                    domain_context=spec.domain_context,
                    explainer=clients.explainer,
                    validator=clients.validator,
                    tau=tau,
                    X_sample=X_val,
                )
                row = {
                    "dataset": spec.name,
                    "sr_fit_idx": fit_idx,
                    "llm_run_idx": llm_idx,
                    "sr_seed": sr_seed,
                    "sr_expression": sr.expression_str,
                    "sr_r2_test": sr.r2_test,
                    "sr_complexity": sr.complexity,
                    "c_star": result.c_star,
                    "converged": result.converged,
                    "latency_s": result.latency_s,
                    "delta_c0": result.delta_c0,
                    "delta_c1": result.delta_c1,
                    "delta_c2": result.delta_c2,
                    "delta_c3": result.delta_c3,
                    "delta_c4": result.delta_c4,
                    "error_message": "",
                }
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"    LLM run failed: {error}")
                row = _failed_row(spec.name, fit_idx, llm_idx, sr_seed, error=error)
                row["sr_expression"] = sr.expression_str
                row["sr_r2_test"] = sr.r2_test
                row["sr_complexity"] = sr.complexity

            rows.append(row)

    return rows


# Static fieldnames — never derive from rows[0].keys() (see CLAUDE.md).
CSV_FIELDNAMES = [
    "dataset", "sr_fit_idx", "llm_run_idx", "sr_seed",
    "sr_expression", "sr_r2_test", "sr_complexity",
    "c_star", "converged", "latency_s",
    "delta_c0", "delta_c1", "delta_c2", "delta_c3", "delta_c4",
    "error_message",
]


def _failed_row(dataset: str, fit_idx: int, llm_idx: int, sr_seed: int, error: str = "") -> dict:
    return {
        "dataset": dataset,
        "sr_fit_idx": fit_idx,
        "llm_run_idx": llm_idx,
        "sr_seed": sr_seed,
        "sr_expression": "",
        "sr_r2_test": float("nan"),
        "sr_complexity": -1,
        "c_star": -1,
        "converged": False,
        "latency_s": 0.0,
        "delta_c0": -1.0,
        "delta_c1": -1.0,
        "delta_c2": -1.0,
        "delta_c3": -1.0,
        "delta_c4": -1.0,
        "error_message": error,
    }