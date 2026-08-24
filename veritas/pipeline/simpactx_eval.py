"""SIMPACT-X evaluation pipeline (local installation).

Runs the full veritas pipeline (symex + SIMPACT-X) over N instances per
dataset and collects EF and MF metrics for the paper figures.

MF is computed once per dataset (it measures the SR model's relationship
with the data, not per-instance). EF is computed per instance.

Requires: pip install veritas[local]
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from symex.sr.dataset_spec import DatasetSpec
    from symex.sr.expression import adaptive_tau, evaluate_expr
    from symex.sr.fitter import SRBackend, fit_sr, load_dataset
    from simpactx.fidelity.model_fidelity import MFResult, compute_model_fidelity
    from simpactx.impact.shap_calculator import compute_shap
except ImportError as _e:
    raise ImportError(
        "veritas[local] requires symex and simpactx to be installed.\n"
        f"Missing: {_e}"
    ) from _e

from veritas.pipeline.grouped_split import grouped_train_test_split, load_groups
from veritas.pipeline.run_instance import Clients, run_instance


@dataclass
class SimpactxEvalConfig:
    n_instances: int = 20
    n_iterations: int = 40
    test_size: float = 0.2
    data_seed: int = 42
    sr_seed: int = 0
    backend: SRBackend = "pysr"
    top_k_shap: int = 3
    local_max_rounds: int = 3


CSV_FIELDNAMES = [
    "dataset", "instance_idx", "sr_expression", "sr_r2_test", "sr_complexity",
    "c_star", "sr_converged",
    "ef_composite", "ef_direction_accuracy", "ef_top_k_coverage", "ef_rank_correlation",
    "local_converged", "local_rounds_used", "local_latency_s",
    "mf_composite", "mf_rho_pdp", "mf_monotonicity", "mf_rho_rank",
    "error_message",
]


def run_simpactx_evaluation(
    spec: DatasetSpec,
    clients: Clients,
    config: SimpactxEvalConfig | None = None,
) -> list[dict]:
    """
    Run the full pipeline over n_instances test instances for one dataset.

    MF is computed once (model-level metric) and attached to every row.
    EF is computed per instance by the regeneration loop.

    Returns a list of row dicts matching CSV_FIELDNAMES.
    """
    if config is None:
        config = SimpactxEvalConfig()

    try:
        X, y, feature_names = load_dataset(spec, seed=config.data_seed)
        groups = load_groups(spec)
        X_train, X_test, y_train, y_test = grouped_train_test_split(
            X, y, groups, test_size=config.test_size, seed=config.data_seed
        )

        n_instances = min(config.n_instances, len(X_test))

        # ── Fit SR model once (for MF computation) ───────────────────────────────
        print(f"  Fitting SR model for MF computation (seed={config.sr_seed}) …")
        sr_for_mf = fit_sr(
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            spec=spec, feature_names=feature_names,
            seed=config.sr_seed, n_iterations=config.n_iterations,
            backend=config.backend,
        )

        def predict_fn(X: np.ndarray) -> np.ndarray:
            return evaluate_expr(sr_for_mf.sympy_expr, X, feature_names)

        # ── MF: model-level metric (computed once per dataset) ───────────────────
        print("  Computing model fidelity (MF) …")
        shap_global_result = compute_shap(
            predict_fn=predict_fn,
            X_train=X_train, X_test=X_test,
            instance_idx=0,
            feature_names=feature_names,
        )
        mf: MFResult = compute_model_fidelity(
            predict_fn=predict_fn,
            X=X_train,
            y=y_train,
            feature_names=feature_names,
            shap_global=shap_global_result.global_importance,
        )
        print(f"  MF composite = {mf.composite:.3f}  "
              f"(rho_pdp={mf.rho_pdp:.2f}, mono={mf.monotonicity:.2f}, rho_rank={mf.rho_rank:.2f})")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"  Failed to load/fit dataset '{spec.name}': {error}")
        return [_failed_row(spec.name, 0, None, error=error)]

    # ── EF: per-instance metric ───────────────────────────────────────────────
    rows: list[dict] = []
    for idx in range(n_instances):
        print(f"  Instance {idx + 1}/{n_instances} …")
        try:
            result = run_instance(
                X_train=X_train, y_train=y_train,
                X_test=X_test, y_test=y_test,
                instance_idx=idx,
                spec=spec, feature_names=feature_names,
                clients=clients,
                sr_seed=config.sr_seed,
                n_iterations=config.n_iterations,
                backend=config.backend,
                top_k_shap=config.top_k_shap,
                local_max_rounds=config.local_max_rounds,
            )
            ef = result.local_ef
            row = {
                "dataset": spec.name,
                "instance_idx": idx,
                "sr_expression": result.sr_expression,
                "sr_r2_test": result.r2_test,
                "sr_complexity": result.sr_complexity,
                "c_star": result.c_star,
                "sr_converged": result.sr_converged,
                "ef_composite": ef.composite if ef else float("nan"),
                "ef_direction_accuracy": ef.direction_accuracy if ef else float("nan"),
                "ef_top_k_coverage": ef.top_k_coverage if ef else float("nan"),
                "ef_rank_correlation": ef.rank_correlation if ef else float("nan"),
                "local_converged": result.local_converged,
                "local_rounds_used": result.local_rounds_used,
                "local_latency_s": result.local_latency_s,
                "mf_composite": mf.composite,
                "mf_rho_pdp": mf.rho_pdp,
                "mf_monotonicity": mf.monotonicity,
                "mf_rho_rank": mf.rho_rank,
                "error_message": "",
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"    Instance {idx} failed: {error}")
            row = _failed_row(spec.name, idx, mf, error=error)

        rows.append(row)

    return rows


def write_simpactx_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def append_simpactx_csv(rows: list[dict], path: str | Path) -> None:
    """Append rows, writing the header only if the file is new/empty.

    Used to write results incrementally (e.g. per dataset in a `--dataset all`
    run) so a later failure doesn't lose rows already written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def read_simpactx_csv(path: str | Path) -> list[dict]:
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _failed_row(dataset: str, instance_idx: int, mf: MFResult | None, error: str = "") -> dict:
    return {
        "dataset": dataset,
        "instance_idx": instance_idx,
        "sr_expression": "",
        "sr_r2_test": float("nan"),
        "sr_complexity": -1,
        "c_star": -1,
        "sr_converged": False,
        "ef_composite": float("nan"),
        "ef_direction_accuracy": float("nan"),
        "ef_top_k_coverage": float("nan"),
        "ef_rank_correlation": float("nan"),
        "local_converged": False,
        "local_rounds_used": 0,
        "local_latency_s": 0.0,
        "mf_composite": mf.composite if mf else float("nan"),
        "mf_rho_pdp": mf.rho_pdp if mf else float("nan"),
        "mf_monotonicity": mf.monotonicity if mf else float("nan"),
        "mf_rho_rank": mf.rho_rank if mf else float("nan"),
        "error_message": error,
    }