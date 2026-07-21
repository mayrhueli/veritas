"""In-process full pipeline (local installation).

Requires: pip install veritas[local]   (pulls in symex + simpactx)

The veritas REST API (veritas/api.py) does NOT use this module — it
calls symex and simpactx exclusively via HTTP through http_clients.py.
This module is only for the CLI, Streamlit test bench, and notebooks
where both symex and simpactx are installed in the same environment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.model_selection import train_test_split

try:
    from symex.explanation.refinement_loop import (
        RefinementResult,
        refinement_loop,
        sample_uniform_validation_grid,
    )
    from symex.llm.client import OllamaClient
    from symex.sr.dataset_spec import DatasetSpec
    from symex.sr.expression import adaptive_tau, evaluate_expr
    from symex.sr.fitter import SRBackend, fit_sr, load_dataset
    from simpactx.explanation.regeneration import RegenerationResult, regeneration_loop
    from simpactx.fidelity.explanation_fidelity import EFResult
    from simpactx.impact.prototypes import Prototype, find_prototypes
    from simpactx.impact.shap_calculator import SHAPResult, compute_shap
except ImportError as _e:
    raise ImportError(
        "veritas[local] requires symex and simpactx to be installed.\n"
        "Run: pip install 'veritas[local]'\n"
        f"Missing: {_e}"
    ) from _e


@dataclass
class RunResult:
    # ── Global SR explanation (ECXAI refinement loop) ─────────────────────────
    sr_expression: str
    sr_explanation: str
    c_star: int
    sr_converged: bool
    delta_per_level: dict[str, float]
    # ── SR model diagnostics ──────────────────────────────────────────────────
    r2_test: float
    sr_complexity: int
    sr_latency_s: float
    # ── SHAP ─────────────────────────────────────────────────────────────────
    shap_global: dict[str, float]
    shap_local: dict[str, float]
    # ── Prototypes ────────────────────────────────────────────────────────────
    prototypes: list[Prototype]
    # ── Local explanation (SIMPACT-X regeneration loop) ───────────────────────
    local_explanation: str
    local_ef: Optional[EFResult]
    local_critic_score: float
    local_rounds_used: int
    local_converged: bool
    local_latency_s: float


@dataclass
class Clients:
    explainer: OllamaClient   # SR global explanation (explainer container)
    validator: OllamaClient   # SR extraction + numerical check (validator container)
    local: OllamaClient       # local SHAP explanation generation (local-llm container)
    critic: Optional[OllamaClient] = None  # local explanation critic; falls back to local


def run_instance(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    instance_idx: int,
    spec: DatasetSpec,
    feature_names: list[str],
    clients: Clients,
    sr_seed: int = 0,
    n_iterations: int = 40,
    n_prototypes: int = 3,
    backend: SRBackend = "pysr",
    # Local explanation loop config
    use_ef_validator: bool = True,
    use_critic: bool = True,
    local_max_rounds: int = 3,
    top_k_shap: int = 3,
) -> RunResult:
    """
    Full VERITAS pipeline for a single instance.

    Global explanation path (ECXAI):
      1. Fit SR model on (X_train, y_train).
      2. Run complexity-adaptive refinement loop (c0→c4, δ=max|...|, τ=0.02σ_y,
         200 uniform samples) to get a numerically faithful SR explanation.

    Local explanation path (SIMPACT-X):
      3. Compute SHAP global (permutation-based) + local (KernelExplainer).
      4. Find k-NN prototypes from training set.
      5. Run self-correcting regeneration loop with EF validation + critic,
         using the SR explanation as a mechanistic backbone in the prompt.
    """
    # ── 1. SR fit ─────────────────────────────────────────────────────────────
    sr = fit_sr(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        spec=spec, feature_names=feature_names,
        seed=sr_seed, n_iterations=n_iterations, backend=backend,
    )

    # ── 2. Global SR explanation via (1+1)-ES refinement loop (ECXAI) ─────────
    tau = adaptive_tau(y_train)
    X_val = sample_uniform_validation_grid(X_train, n=200)
    refinement: RefinementResult = refinement_loop(
        sr_result=sr,
        domain_context=spec.domain_context,
        explainer=clients.explainer,
        validator=clients.validator,
        tau=tau,
        X_sample=X_val,
    )

    # ── 3. SHAP ───────────────────────────────────────────────────────────────
    def predict_fn(X: np.ndarray) -> np.ndarray:
        return evaluate_expr(sr.sympy_expr, X, feature_names)

    shap_result: SHAPResult = compute_shap(
        predict_fn=predict_fn,
        X_train=X_train, X_test=X_test,
        instance_idx=instance_idx,
        feature_names=feature_names,
    )

    # ── 4. Prototypes ─────────────────────────────────────────────────────────
    instance_vec = X_test[instance_idx]
    prototypes = find_prototypes(
        X_train=X_train, y_train=y_train,
        instance=instance_vec, feature_names=feature_names,
        k=n_prototypes,
    )

    # ── 5. Local explanation via self-correcting regeneration loop ─────────────
    predicted_value = float(evaluate_expr(sr.sympy_expr, X_test[[instance_idx]], feature_names)[0])
    instance_values = {name: float(instance_vec[i]) for i, name in enumerate(feature_names)}
    critic_client = clients.critic if clients.critic is not None else clients.local

    local: RegenerationResult = regeneration_loop(
        shap_local=shap_result.local_values,
        feature_names=feature_names,
        domain_context=spec.domain_context,
        explainer=clients.local,
        critic_client=critic_client if use_critic else None,
        instance_values=instance_values,
        predicted_value=predicted_value,
        use_validator=use_ef_validator,
        use_critic=use_critic,
        max_rounds=local_max_rounds,
        top_k=top_k_shap,
        # Bridge: ECXAI global SR explanation as mechanistic backbone for SIMPACT-X
        sr_explanation=refinement.explanation if refinement.converged else None,
        prototypes=prototypes,
    )

    return RunResult(
        sr_expression=sr.expression_str,
        sr_explanation=refinement.explanation,
        c_star=refinement.c_star,
        sr_converged=refinement.converged,
        delta_per_level=refinement.as_delta_dict(),
        r2_test=sr.r2_test,
        sr_complexity=sr.complexity,
        sr_latency_s=refinement.latency_s,
        shap_global=shap_result.global_importance,
        shap_local=shap_result.local_values,
        prototypes=prototypes,
        local_explanation=local.explanation,
        local_ef=local.ef,
        local_critic_score=local.critic_score,
        local_rounds_used=local.rounds_used,
        local_converged=local.converged,
        local_latency_s=local.latency_s,
    )


def run_instance_from_spec(
    spec: DatasetSpec,
    instance_idx: int,
    clients: Clients,
    test_size: float = 0.2,
    data_seed: int = 42,
    sr_seed: int = 0,
    n_iterations: int = 40,
    backend: SRBackend = "pysr",
) -> RunResult:
    """Convenience wrapper that loads data from spec before calling run_instance."""
    X, y, feature_names = load_dataset(spec, seed=data_seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=data_seed
    )
    return run_instance(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        instance_idx=instance_idx,
        spec=spec, feature_names=feature_names,
        clients=clients,
        sr_seed=sr_seed, n_iterations=n_iterations,
        backend=backend,
    )
