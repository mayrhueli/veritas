"""Combined benchmark: symex refinement loop + SIMPACT-X evaluation.

For each SR fit:
  1. Fit SR model once.
  2. Compute MF (model-level, once per fit).
  3. Run n_llm_runs refinement loops → symex variance data.
  4. Run n_instances SIMPACT-X evaluations (using the best SR
     explanation as mechanistic backbone) → EF data.

Writes two CSVs:
  - symex_rows  : dataset × sr_fit × llm_run  (c_star, delta, converged …)
  - simpactx_rows: dataset × sr_fit × instance (ef, mf, local_converged …)

Requires: pip install veritas[local]
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from symex.explanation.refinement_loop import (
        refinement_loop,
        sample_uniform_validation_grid,
    )
    from symex.sr.dataset_spec import DatasetSpec
    from symex.sr.expression import adaptive_tau, evaluate_expr
    from symex.sr.fitter import SRBackend, fit_sr, load_dataset
    from simpactx.explanation.regeneration import regeneration_loop
    from simpactx.fidelity.model_fidelity import compute_model_fidelity
    from simpactx.impact.prototypes import find_prototypes
    from simpactx.impact.shap_calculator import compute_shap
except ImportError as _e:
    raise ImportError(
        "veritas[local] requires symex and simpactx to be installed.\n"
        f"Missing: {_e}"
    ) from _e

from veritas.pipeline.grouped_split import grouped_train_test_split, load_groups
from veritas.pipeline.run_instance import Clients


@dataclass
class FullBenchmarkConfig:
    n_sr_fits: int = 10
    n_llm_runs: int = 5
    n_instances: int = 20
    n_iterations: int = 40
    test_size: float = 0.2
    data_seed: int = 42
    base_seed: int = 0
    backend: SRBackend = "pysr"
    top_k_shap: int = 3
    local_max_rounds: int = 3
    n_prototypes: int = 3


SYMEX_FIELDNAMES = [
    "dataset", "sr_fit_idx", "llm_run_idx", "sr_seed",
    "sr_expression", "sr_r2_test", "sr_complexity",
    "c_star", "converged", "latency_s",
    "delta_c0", "delta_c1", "delta_c2", "delta_c3", "delta_c4",
    "error_message",
]

SIMPACTX_FIELDNAMES = [
    "dataset", "sr_fit_idx", "sr_seed", "instance_idx",
    "sr_expression", "sr_r2_test", "sr_complexity",
    "c_star", "sr_converged",
    "ef_composite", "ef_direction_accuracy", "ef_top_k_coverage", "ef_rank_correlation",
    "local_converged", "local_rounds_used", "local_latency_s",
    "mf_composite", "mf_rho_pdp", "mf_monotonicity", "mf_rho_rank",
    "error_message",
]


def run_full_benchmark(
    spec: DatasetSpec,
    clients: Clients,
    config: FullBenchmarkConfig | None = None,
) -> tuple[list[dict], list[dict]]:
    """
    Run combined benchmark for one dataset.

    Returns (symex_rows, simpactx_rows).
    """
    if config is None:
        config = FullBenchmarkConfig()

    try:
        X, y, feature_names = load_dataset(spec, seed=config.data_seed)
        groups = load_groups(spec)
        X_train, X_test, y_train, y_test = grouped_train_test_split(
            X, y, groups, test_size=config.test_size, seed=config.data_seed
        )
        tau = adaptive_tau(y_train)
        X_val = sample_uniform_validation_grid(X_train, n=200)
        n_instances = min(config.n_instances, len(X_test))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"  Failed to load/split dataset '{spec.name}': {error}")
        return (
            [_failed_symex_row(spec.name, 0, 0, 0, error=error)],
            [_failed_simpactx_row(spec.name, 0, 0, 0, error=error)],
        )

    symex_rows: list[dict] = []
    simpactx_rows: list[dict] = []

    for fit_idx in range(config.n_sr_fits):
        sr_seed = config.base_seed + fit_idx * 97
        print(f"  SR fit {fit_idx + 1}/{config.n_sr_fits} (seed={sr_seed}) …")

        # ── 1. Fit SR model ──────────────────────────────────────────────────────
        try:
            sr = fit_sr(
                X_train=X_train, y_train=y_train,
                X_test=X_test, y_test=y_test,
                spec=spec, feature_names=feature_names,
                seed=sr_seed, n_iterations=config.n_iterations,
                backend=config.backend,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"    SR fit failed: {error}")
            for llm_idx in range(config.n_llm_runs):
                symex_rows.append(_failed_symex_row(spec.name, fit_idx, llm_idx, sr_seed, error=error))
            for inst_idx in range(n_instances):
                simpactx_rows.append(_failed_simpactx_row(spec.name, fit_idx, sr_seed, inst_idx, error=error))
            continue

        # ── 2. MF (model-level, once per SR fit) ─────────────────────────────────
        print(f"    Computing MF …")
        def predict_fn(X: np.ndarray) -> np.ndarray:
            return evaluate_expr(sr.sympy_expr, X, feature_names)

        try:
            shap_global_result = compute_shap(
                predict_fn=predict_fn,
                X_train=X_train, X_test=X_test,
                instance_idx=0, feature_names=feature_names,
            )
            mf = compute_model_fidelity(
                predict_fn=predict_fn,
                X=X_train, y=y_train,
                feature_names=feature_names,
                shap_global=shap_global_result.global_importance,
            )
            print(f"    MF={mf.composite:.3f}")
        except Exception as exc:
            print(f"    MF failed: {exc}")
            mf = None

        # ── 3. symex refinement loops (n_llm_runs for variance) ──────────────────
        best_refinement = None
        for llm_idx in range(config.n_llm_runs):
            print(f"    LLM run {llm_idx + 1}/{config.n_llm_runs} …")
            try:
                ref = refinement_loop(
                    sr_result=sr,
                    domain_context=spec.domain_context,
                    explainer=clients.explainer,
                    validator=clients.validator,
                    tau=tau,
                    X_sample=X_val,
                )
                symex_rows.append({
                    "dataset": spec.name,
                    "sr_fit_idx": fit_idx,
                    "llm_run_idx": llm_idx,
                    "sr_seed": sr_seed,
                    "sr_expression": sr.expression_str,
                    "sr_r2_test": sr.r2_test,
                    "sr_complexity": sr.complexity,
                    "c_star": ref.c_star,
                    "converged": ref.converged,
                    "latency_s": ref.latency_s,
                    "delta_c0": ref.delta_c0,
                    "delta_c1": ref.delta_c1,
                    "delta_c2": ref.delta_c2,
                    "delta_c3": ref.delta_c3,
                    "delta_c4": ref.delta_c4,
                    "error_message": "",
                })
                # Keep the first converged explanation as backbone for SIMPACT-X
                if best_refinement is None or (ref.converged and not best_refinement.converged):
                    best_refinement = ref
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"    LLM run failed: {error}")
                symex_rows.append(_failed_symex_row(spec.name, fit_idx, llm_idx, sr_seed,
                                                     sr.expression_str, sr.r2_test, sr.complexity,
                                                     error=error))

        # ── 4. SIMPACT-X evaluation (n_instances) ────────────────────────────
        sr_explanation_backbone = (
            best_refinement.explanation
            if best_refinement and best_refinement.converged
            else None
        )

        for inst_idx in range(n_instances):
            print(f"    SIMPACT-X instance {inst_idx + 1}/{n_instances} …")
            try:
                shap_result = compute_shap(
                    predict_fn=predict_fn,
                    X_train=X_train, X_test=X_test,
                    instance_idx=inst_idx, feature_names=feature_names,
                )
                instance_vec = X_test[inst_idx]
                prototypes = find_prototypes(
                    X_train=X_train, y_train=y_train,
                    instance=instance_vec, feature_names=feature_names,
                    k=config.n_prototypes,
                )
                predicted_value = float(predict_fn(X_test[[inst_idx]])[0])
                instance_values = {
                    name: float(instance_vec[i])
                    for i, name in enumerate(feature_names)
                }
                local = regeneration_loop(
                    shap_local=shap_result.local_values,
                    feature_names=feature_names,
                    domain_context=spec.domain_context,
                    explainer=clients.local,
                    instance_values=instance_values,
                    predicted_value=predicted_value,
                    use_validator=True,
                    max_rounds=config.local_max_rounds,
                    top_k=config.top_k_shap,
                    sr_explanation=sr_explanation_backbone,
                    prototypes=prototypes,
                )
                ef = local.ef
                simpactx_rows.append({
                    "dataset": spec.name,
                    "sr_fit_idx": fit_idx,
                    "sr_seed": sr_seed,
                    "instance_idx": inst_idx,
                    "sr_expression": sr.expression_str,
                    "sr_r2_test": sr.r2_test,
                    "sr_complexity": sr.complexity,
                    "c_star": best_refinement.c_star if best_refinement else -1,
                    "sr_converged": best_refinement.converged if best_refinement else False,
                    "ef_composite": ef.composite if ef else float("nan"),
                    "ef_direction_accuracy": ef.direction_accuracy if ef else float("nan"),
                    "ef_top_k_coverage": ef.top_k_coverage if ef else float("nan"),
                    "ef_rank_correlation": ef.rank_correlation if ef else float("nan"),
                    "local_converged": local.converged,
                    "local_rounds_used": local.rounds_used,
                    "local_latency_s": local.latency_s,
                    "mf_composite": mf.composite if mf else float("nan"),
                    "mf_rho_pdp": mf.rho_pdp if mf else float("nan"),
                    "mf_monotonicity": mf.monotonicity if mf else float("nan"),
                    "mf_rho_rank": mf.rho_rank if mf else float("nan"),
                    "error_message": "",
                })
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"    Instance {inst_idx} failed: {error}")
                simpactx_rows.append(_failed_simpactx_row(
                    spec.name, fit_idx, sr_seed, inst_idx, sr, best_refinement, mf, error=error
                ))

    return symex_rows, simpactx_rows


def write_csv(rows: list[dict], fieldnames: list[str], path: str | Path) -> None:
    """Overwrite CSV with all rows (used for final write)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_csv(rows: list[dict], fieldnames: list[str], path: str | Path) -> None:
    """Append rows to CSV, writing header only when the file is new/empty."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _failed_symex_row(dataset, fit_idx, llm_idx, sr_seed,
                       expr="", r2=float("nan"), complexity=-1, error: str = "") -> dict:
    return {
        "dataset": dataset, "sr_fit_idx": fit_idx, "llm_run_idx": llm_idx,
        "sr_seed": sr_seed, "sr_expression": expr, "sr_r2_test": r2,
        "sr_complexity": complexity, "c_star": -1, "converged": False,
        "latency_s": 0.0,
        "delta_c0": -1.0, "delta_c1": -1.0, "delta_c2": -1.0,
        "delta_c3": -1.0, "delta_c4": -1.0,
        "error_message": error,
    }


def _failed_simpactx_row(dataset, fit_idx, sr_seed, inst_idx,
                          sr=None, ref=None, mf=None, error: str = "") -> dict:
    return {
        "dataset": dataset, "sr_fit_idx": fit_idx, "sr_seed": sr_seed,
        "instance_idx": inst_idx,
        "sr_expression": sr.expression_str if sr else "",
        "sr_r2_test": sr.r2_test if sr else float("nan"),
        "sr_complexity": sr.complexity if sr else -1,
        "c_star": ref.c_star if ref else -1,
        "sr_converged": ref.converged if ref else False,
        "ef_composite": float("nan"), "ef_direction_accuracy": float("nan"),
        "ef_top_k_coverage": float("nan"), "ef_rank_correlation": float("nan"),
        "local_converged": False, "local_rounds_used": 0, "local_latency_s": 0.0,
        "mf_composite": mf.composite if mf else float("nan"),
        "mf_rho_pdp": mf.rho_pdp if mf else float("nan"),
        "mf_monotonicity": mf.monotonicity if mf else float("nan"),
        "mf_rho_rank": mf.rho_rank if mf else float("nan"),
        "error_message": error,
    }