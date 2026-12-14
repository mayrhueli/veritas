"""Request and response models of veritas and of the two services it calls.

veritas does not import symex or simpactx. The models above the "veritas"
line are its own copy of the services' wire format; tests/test_contract.py
compares them with the services' models.
"""
from __future__ import annotations

from pydantic import BaseModel


class SRFitConfig(BaseModel):
    pysr_binary_ops: list[str] = ["+", "-", "*", "/"]
    pysr_unary_ops: list[str] = []
    pysr_parsimony: float = 0.0032
    pysr_maxsize: int = 20
    populations: int = 15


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


class SRResultResponse(BaseModel):
    expression_str: str
    r2_train: float
    r2_test: float
    complexity: int
    feature_names: list[str]


class SRExplainRequest(BaseModel):
    expression_str: str
    feature_names: list[str]
    domain_context: str
    X_train: list[list[float]]
    y_train: list[float]


class RefinementResponse(BaseModel):
    explanation: str
    c_star: int
    converged: bool
    latency_s: float
    # -1: level not reached. null: extraction failed at that level.
    delta_c0: float | None
    delta_c1: float | None
    delta_c2: float | None
    delta_c3: float | None
    delta_c4: float | None


class SHAPRequest(BaseModel):
    expression_str: str
    feature_names: list[str]
    X_train: list[list[float]]
    X_test: list[list[float]]
    instance_idx: int
    max_background: int = 100


class SHAPResponse(BaseModel):
    global_importance: dict[str, float]
    local_values: dict[str, float]


class PrototypesRequest(BaseModel):
    X_train: list[list[float]]
    y_train: list[float]
    instance: list[float]
    feature_names: list[str]
    k: int = 3
    shap_local: dict[str, float] | None = None
    top_k_shap: int = 8
    groups: list | None = None
    instance_group: str | None = None


class PrototypeItem(BaseModel):
    index: int
    feature_values: dict[str, float]
    target_value: float
    distance_to_instance: float


class LocalExplainRequest(BaseModel):
    shap_local: dict[str, float]
    feature_names: list[str]
    domain_context: str
    instance_values: dict[str, float] = {}
    predicted_value: float | None = None
    sr_explanation: str | None = None
    prototypes: list[PrototypeItem] = []
    use_validator: bool = True
    max_rounds: int = 3
    top_k: int = 3


class EFRequest(BaseModel):
    explanation: str
    shap_local: dict[str, float]
    feature_names: list[str]
    top_k: int = 3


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
    ef: EFResponse | None
    rounds_used: int
    converged: bool
    latency_s: float


# veritas


class MFRequest(BaseModel):
    expression_str: str
    feature_names: list[str]
    X: list[list[float]]
    y: list[float]
    shap_global: dict[str, float]


class MFResponse(BaseModel):
    rho_pdp: float
    monotonicity: float
    rho_rank: float
    composite: float
    per_feature_pdp_corr: dict[str, float]
    per_feature_monotonicity: dict[str, float]
    permutation_importance: dict[str, float]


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
    sr_expression: str
    r2_test: float
    sr_complexity: int
    mf: MFResponse
    sr_explanation: str
    c_star: int
    sr_converged: bool
    sr_latency_s: float
    delta_per_level: dict[str, float | None]
    shap_global: dict[str, float]
    shap_local: dict[str, float]
    prototypes: list[PrototypeItem]
    local_explanation: str
    local_ef: EFResponse | None
    local_rounds_used: int
    local_converged: bool
    local_latency_s: float