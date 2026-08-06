"""Pydantic schemas for the veritas REST API and its HTTP clients.

These schemas are intentionally self-contained — they do not import from
symex or simpactx — so that veritas can be extracted to its own repo
without changes to this file.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


# ── Shared sub-schemas (mirrored from symex / simpactx for wire isolation) ─────

class SRFitConfig(BaseModel):
    pysr_binary_ops: list[str] = ["+", "-", "*", "/"]
    pysr_unary_ops: list[str] = []
    pysr_parsimony: float = 0.0032
    pysr_maxsize: int = 20
    populations: int = 15


class SRResultResponse(BaseModel):
    expression_str: str
    r2_train: float
    r2_test: float
    complexity: int
    feature_names: list[str]


class RefinementResponse(BaseModel):
    explanation: str
    c_star: int
    converged: bool
    latency_s: float
    delta_c0: float
    delta_c1: float
    delta_c2: float
    delta_c3: float
    delta_c4: float


class SHAPResponse(BaseModel):
    global_importance: dict[str, float]
    local_values: dict[str, float]


class PrototypeItem(BaseModel):
    index: int
    feature_values: dict[str, float]
    target_value: float
    distance_to_instance: float


class EFResponse(BaseModel):
    direction_accuracy: float
    top_k_coverage: float
    rank_correlation: float
    composite: float
    k: int
    wrong_direction_features: list[str]
    missing_top_k_features: list[str]


class LocalExplainResponse(BaseModel):
    explanation: str
    ef: Optional[EFResponse]
    rounds_used: int
    converged: bool
    latency_s: float


# ── symex client request schemas ────────────────────────────────────────────────

class SRFitRequest(BaseModel):
    X_train: list[list[float]]
    y_train: list[float]
    X_test: list[list[float]]
    y_test: list[float]
    feature_names: list[str]
    sr_config: SRFitConfig = SRFitConfig()
    seed: int = 0
    n_iterations: int = 40
    backend: str = "pysr"


class SRExplainRequest(BaseModel):
    expression_str: str
    feature_names: list[str]
    domain_context: str
    X_train: list[list[float]]
    y_train: list[float]


# ── simpactx client request schemas ───────────────────────────────────────────────

class SHAPRequest(BaseModel):
    expression_str: str
    feature_names: list[str]
    X_train: list[list[float]]
    X_test: list[list[float]]
    instance_idx: int
    max_background: int = 100


class PrototypesRequest(BaseModel):
    X_train: list[list[float]]
    y_train: list[float]
    instance: list[float]
    feature_names: list[str]
    k: int = 3
    shap_local: Optional[dict[str, float]] = None
    top_k_shap: int = 8
    groups: Optional[list] = None
    instance_group: Optional[str] = None


class LocalExplainRequest(BaseModel):
    shap_local: dict[str, float]
    feature_names: list[str]
    domain_context: str
    instance_values: dict[str, float] = {}
    predicted_value: Optional[float] = None
    sr_explanation: Optional[str] = None
    prototypes: list[PrototypeItem] = []
    use_validator: bool = True
    max_rounds: int = 3
    top_k: int = 3


class EFRequest(BaseModel):
    explanation: str
    shap_local: dict[str, float]
    feature_names: list[str]
    top_k: int = 3


# ── veritas /run request + response ───────────────────────────────────────────────

class RunConfig(BaseModel):
    sr_seed: int = 0
    n_iterations: int = 40
    backend: str = "pysr"
    n_prototypes: int = 3
    use_ef_validator: bool = True
    local_max_rounds: int = 3
    top_k_shap: int = 3


class RunRequest(BaseModel):
    X_train: list[list[float]]
    y_train: list[float]
    X_test: list[list[float]]
    y_test: list[float]
    instance_idx: int
    feature_names: list[str]
    domain_context: str
    sr_config: SRFitConfig = SRFitConfig()
    run_config: RunConfig = RunConfig()


class RunResponse(BaseModel):
    # SR
    sr_expression: str
    r2_test: float
    sr_complexity: int
    # Global explanation (symex)
    sr_explanation: str
    c_star: int
    sr_converged: bool
    sr_latency_s: float
    delta_per_level: dict[str, float]
    # SHAP
    shap_global: dict[str, float]
    shap_local: dict[str, float]
    # Prototypes
    prototypes: list[PrototypeItem]
    # Local explanation (simpactx)
    local_explanation: str
    local_ef: Optional[EFResponse]
    local_rounds_used: int
    local_converged: bool
    local_latency_s: float