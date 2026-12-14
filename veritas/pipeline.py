"""The VERITAS pipeline for one instance, run against the two services."""
from __future__ import annotations

import numpy as np
import sympy as sp

from veritas.http_clients import SimpactxClient, SymexClient
from veritas.model_fidelity import compute_model_fidelity
from veritas.schemas import (
    LocalExplainRequest,
    MFRequest,
    MFResponse,
    PrototypesRequest,
    RunRequest,
    RunResponse,
    SHAPRequest,
    SRExplainRequest,
    SRFitRequest,
)


def expression_predictor(expression_str: str, feature_names: list[str]):
    """Prediction function of an SR expression; variables may be written as
    feature names or as x0..xN."""
    symbols = [sp.Symbol(f"x{i}") for i in range(len(feature_names))]
    names = {f"x{i}": s for i, s in enumerate(symbols)}
    names.update(dict(zip(feature_names, symbols, strict=True)))
    fn = sp.lambdify(symbols, sp.sympify(expression_str, locals=names), "numpy")

    def predict(X: np.ndarray) -> np.ndarray:
        return np.asarray(fn(*[X[:, i] for i in range(X.shape[1])]), dtype=float)

    return predict


def model_fidelity(body: MFRequest) -> MFResponse:
    mf = compute_model_fidelity(
        predict_fn=expression_predictor(body.expression_str, body.feature_names),
        X=np.array(body.X, dtype=float),
        y=np.array(body.y, dtype=float),
        feature_names=body.feature_names,
        shap_global=body.shap_global,
    )
    return MFResponse(
        rho_pdp=mf.rho_pdp,
        monotonicity=mf.monotonicity,
        rho_rank=mf.rho_rank,
        composite=mf.composite,
        per_feature_pdp_corr=mf.per_feature_pdp_corr,
        per_feature_monotonicity=mf.per_feature_monotonicity,
        permutation_importance=mf.permutation_importance,
    )


def run_pipeline(body: RunRequest, symex: SymexClient, simpactx: SimpactxClient) -> RunResponse:
    """SR fit -> global explanation -> SHAP -> model fidelity -> similar
    instances -> local explanation.

    The global explanation is passed on to the local one (the bridge) only
    if the validator accepted it.
    """
    cfg = body.run_config
    names = body.feature_names

    sr = symex.fit(SRFitRequest(
        X_train=body.X_train, y_train=body.y_train, X_test=body.X_test, y_test=body.y_test,
        feature_names=names, sr_config=body.sr_config,
        seed=cfg.sr_seed, n_iterations=cfg.n_iterations, backend=cfg.backend,
    ))
    refinement = symex.explain(SRExplainRequest(
        expression_str=sr.expression_str, feature_names=sr.feature_names,
        domain_context=body.domain_context, X_train=body.X_train, y_train=body.y_train,
    ))
    shap = simpactx.shap(SHAPRequest(
        expression_str=sr.expression_str, feature_names=sr.feature_names,
        X_train=body.X_train, X_test=body.X_test, instance_idx=body.instance_idx,
    ))
    mf = model_fidelity(MFRequest(
        expression_str=sr.expression_str, feature_names=names,
        X=body.X_train, y=body.y_train, shap_global=shap.global_importance,
    ))

    instance = body.X_test[body.instance_idx]
    prototypes = simpactx.prototypes(PrototypesRequest(
        X_train=body.X_train, y_train=body.y_train, instance=instance,
        feature_names=names, k=cfg.n_prototypes,
    ))
    predict = expression_predictor(sr.expression_str, names)
    local = simpactx.explain(LocalExplainRequest(
        shap_local=shap.local_values,
        feature_names=names,
        domain_context=body.domain_context,
        instance_values=dict(zip(names, instance, strict=True)),
        predicted_value=float(np.ravel(predict(np.array([instance], dtype=float)))[0]),
        sr_explanation=refinement.explanation if refinement.converged else None,
        prototypes=prototypes,
        use_validator=cfg.use_ef_validator,
        max_rounds=cfg.local_max_rounds,
        top_k=cfg.top_k_shap,
    ))

    return RunResponse(
        sr_expression=sr.expression_str,
        r2_test=sr.r2_test,
        sr_complexity=sr.complexity,
        mf=mf,
        sr_explanation=refinement.explanation,
        c_star=refinement.c_star,
        sr_converged=refinement.converged,
        sr_latency_s=refinement.latency_s,
        delta_per_level={f"delta_c{i}": getattr(refinement, f"delta_c{i}") for i in range(5)},
        shap_global=shap.global_importance,
        shap_local=shap.local_values,
        prototypes=prototypes,
        local_explanation=local.explanation,
        local_ef=local.ef,
        local_rounds_used=local.rounds_used,
        local_converged=local.converged,
        local_latency_s=local.latency_s,
    )