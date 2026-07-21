"""veritas REST API — orchestrates symex and simpactx via HTTP.

Endpoints
---------
GET  /health          liveness probe (also checks downstream services)
POST /run             full VERITAS pipeline for one instance
GET  /               serves the web UI (SPA)
GET  /ui/*            serves static UI assets
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from veritas.http_clients import SimpactxClient, SymexClient
from veritas.schemas import (
    LocalExplainRequest,
    PrototypeItem,
    PrototypesRequest,
    RunRequest,
    RunResponse,
    SHAPRequest,
    SRExplainRequest,
    SRFitRequest,
)

_UI_DIR = Path(__file__).parent / "ui" / "static"

app = FastAPI(
    title="VERITAS — Combined Pipeline API",
    description=(
        "Orchestrates the symex (global SR explanation) and simpactx "
        "(local SHAP explanation) services into a single VERITAS pipeline call."
    ),
    version="0.1.0",
)

# Mount static assets under /ui so they don't collide with API routes.
if _UI_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(_UI_DIR)), name="ui")

_symex    = SymexClient()
_simpactx = SimpactxClient()


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the single-page web UI."""
    return FileResponse(str(_UI_DIR / "index.html"))


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "veritas",
        "upstream": {
            "symex":    "ok" if _symex.health()    else "unreachable",
            "simpactx": "ok" if _simpactx.health() else "unreachable",
        },
    }


@app.post("/run", response_model=RunResponse)
def run_endpoint(body: RunRequest) -> RunResponse:
    """Full VERITAS pipeline: SR fit → ECXAI global explanation → SHAP →
    prototypes → SIMPACT-X local explanation."""
    cfg = body.run_config
    X_test_list = body.X_test

    # ── 1. SR fit ──────────────────────────────────────────────────────────────
    fit_req = SRFitRequest(
        X_train=body.X_train,
        y_train=body.y_train,
        X_test=body.X_test,
        y_test=body.y_test,
        feature_names=body.feature_names,
        sr_config=body.sr_config,
        seed=cfg.sr_seed,
        n_iterations=cfg.n_iterations,
        backend=cfg.backend,
    )
    try:
        sr = _symex.fit(fit_req)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"symex /fit failed: {exc}") from exc

    # ── 2. Global SR explanation (ECXAI) ───────────────────────────────────────
    explain_req = SRExplainRequest(
        expression_str=sr.expression_str,
        feature_names=sr.feature_names,
        domain_context=body.domain_context,
        X_train=body.X_train,
        y_train=body.y_train,
    )
    try:
        refinement = _symex.explain(explain_req)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"symex /explain failed: {exc}") from exc

    # ── 3. SHAP ────────────────────────────────────────────────────────────────
    shap_req = SHAPRequest(
        expression_str=sr.expression_str,
        feature_names=sr.feature_names,
        X_train=body.X_train,
        X_test=body.X_test,
        instance_idx=body.instance_idx,
    )
    try:
        shap = _simpactx.shap(shap_req)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"simpactx /shap failed: {exc}") from exc

    # ── 4. Prototypes ──────────────────────────────────────────────────────────
    instance = body.X_test[body.instance_idx]
    proto_req = PrototypesRequest(
        X_train=body.X_train,
        y_train=body.y_train,
        instance=instance,
        feature_names=body.feature_names,
        k=cfg.n_prototypes,
    )
    try:
        prototypes: list[PrototypeItem] = _simpactx.prototypes(proto_req)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"simpactx /prototypes failed: {exc}") from exc

    # ── 5. Local explanation (SIMPACT-X) ───────────────────────────────────────
    instance_values = {
        name: float(instance[i]) for i, name in enumerate(body.feature_names)
    }
    # Evaluate predicted value from the expression string using sympy directly.
    # veritas does not import simpactx — it communicates only via HTTP.
    try:
        import sympy as sp
        _syms = {f"x{i}": sp.Symbol(f"x{i}") for i in range(len(body.feature_names))}
        _syms.update({name: _syms[f"x{i}"] for i, name in enumerate(body.feature_names)})
        _expr = sp.sympify(sr.expression_str, locals=_syms)
        _fn = sp.lambdify(list(_syms.values())[:len(body.feature_names)], _expr, "numpy")
        predicted_value = float(_fn(*[float(instance[i]) for i in range(len(body.feature_names))]))
    except Exception:
        predicted_value = None

    sr_explanation = refinement.explanation if refinement.converged else None

    local_req = LocalExplainRequest(
        shap_local=shap.local_values,
        feature_names=body.feature_names,
        domain_context=body.domain_context,
        instance_values=instance_values,
        predicted_value=predicted_value,
        sr_explanation=sr_explanation,
        prototypes=prototypes,
        use_validator=cfg.use_ef_validator,
        use_critic=cfg.use_critic,
        max_rounds=cfg.local_max_rounds,
        top_k=cfg.top_k_shap,
    )
    try:
        local = _simpactx.explain(local_req)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"simpactx /explain failed: {exc}") from exc

    return RunResponse(
        sr_expression=sr.expression_str,
        r2_test=sr.r2_test,
        sr_complexity=sr.complexity,
        sr_explanation=refinement.explanation,
        c_star=refinement.c_star,
        sr_converged=refinement.converged,
        sr_latency_s=refinement.latency_s,
        delta_per_level={
            "delta_c0": refinement.delta_c0,
            "delta_c1": refinement.delta_c1,
            "delta_c2": refinement.delta_c2,
            "delta_c3": refinement.delta_c3,
            "delta_c4": refinement.delta_c4,
        },
        shap_global=shap.global_importance,
        shap_local=shap.local_values,
        prototypes=prototypes,
        local_explanation=local.explanation,
        local_ef=local.ef,
        local_critic_score=local.critic_score,
        local_rounds_used=local.rounds_used,
        local_converged=local.converged,
        local_latency_s=local.latency_s,
    )
