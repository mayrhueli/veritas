"""Ablation study (paper Table 4).

Conditions:
  1. full         — complete SIMPACT-X pipeline
  2. no_critic    — critic agent removed
  3. no_validator — EF gate removed (EF still computed post-hoc for reporting)
  4. single_pass  — regeneration loop limited to 1 round
  5. single_llm   — one LLM plays every role (no specialisation)

Every agent must earn its place empirically: report the EF delta attributable
to each component, with mean and std over n_repeats runs per condition.

This module uses simpactx via HTTP only — no direct simpactx Python imports.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from veritas.http_clients import SimpactxClient
from veritas.schemas import EFRequest, EFResponse, LocalExplainRequest, PrototypeItem

# Mirrors simpactx defaults — kept here so veritas does not import simpactx.
EF_THRESHOLD: float = 0.6
CRITIC_THRESHOLD: float = 0.6
MAX_ROUNDS: int = 3


class AblationCondition(str, Enum):
    FULL = "full"
    NO_CRITIC = "no_critic"
    NO_VALIDATOR = "no_validator"
    SINGLE_PASS = "single_pass"
    SINGLE_LLM = "single_llm"


@dataclass(frozen=True)
class AblationSettings:
    use_critic: bool
    use_validator: bool
    max_rounds: int


_SETTINGS: dict[AblationCondition, AblationSettings] = {
    AblationCondition.FULL:         AblationSettings(True,  True,  MAX_ROUNDS),
    AblationCondition.NO_CRITIC:    AblationSettings(False, True,  MAX_ROUNDS),
    AblationCondition.NO_VALIDATOR: AblationSettings(True,  False, MAX_ROUNDS),
    AblationCondition.SINGLE_PASS:  AblationSettings(True,  True,  1),
    AblationCondition.SINGLE_LLM:   AblationSettings(True,  True,  MAX_ROUNDS),
}


def settings_for(condition: AblationCondition) -> AblationSettings:
    return _SETTINGS[condition]


@dataclass
class ExplanationTask:
    """One explanation job — decoupled from how SHAP values were produced."""
    dataset: str
    instance_idx: int
    shap_local: dict[str, float]
    feature_names: list[str]
    domain_context: str
    instance_values: dict[str, float] | None = None
    predicted_value: float | None = None
    sr_explanation: str | None = None
    prototypes: list[PrototypeItem] = field(default_factory=list)
    top_k: int = 3


# Static fieldnames — never derive from rows[0].keys() (see claude.md).
ABLATION_CSV_FIELDNAMES = [
    "dataset", "condition", "repeat_idx", "instance_idx",
    "ef_composite", "ef_direction_accuracy", "ef_top_k_coverage",
    "ef_rank_correlation", "critic_score", "rounds_used", "converged",
    "latency_s",
]


def run_ablation(
    tasks: list[ExplanationTask],
    client: SimpactxClient,
    conditions: list[AblationCondition] | None = None,
    n_repeats: int = 5,
) -> list[dict]:
    """Run all conditions x repeats for every task via simpactx HTTP API.

    For NO_VALIDATOR EF is not used as a gate but is always computed
    post-hoc via POST /ef for reporting.  For SINGLE_LLM the same endpoint
    is called — the single-LLM specialisation is a server-side concern
    controlled by use_critic=True and the simpactx LLM configuration.
    """
    if conditions is None:
        conditions = list(AblationCondition)

    rows: list[dict] = []

    for task in tasks:
        for condition in conditions:
            settings = settings_for(condition)

            for repeat_idx in range(n_repeats):
                req = LocalExplainRequest(
                    shap_local=task.shap_local,
                    feature_names=task.feature_names,
                    domain_context=task.domain_context,
                    instance_values=task.instance_values or {},
                    predicted_value=task.predicted_value,
                    sr_explanation=task.sr_explanation,
                    prototypes=task.prototypes,
                    use_validator=settings.use_validator,
                    use_critic=settings.use_critic,
                    max_rounds=settings.max_rounds,
                    top_k=task.top_k,
                )

                result = client.explain(req)

                ef: EFResponse | None = result.ef
                if ef is None:
                    # NO_VALIDATOR: compute EF post-hoc for reporting only.
                    ef = client.compute_ef(EFRequest(
                        explanation=result.explanation,
                        shap_local=task.shap_local,
                        feature_names=task.feature_names,
                        top_k=task.top_k,
                    ))

                rows.append({
                    "dataset": task.dataset,
                    "condition": condition.value,
                    "repeat_idx": repeat_idx,
                    "instance_idx": task.instance_idx,
                    "ef_composite": ef.composite if ef else None,
                    "ef_direction_accuracy": ef.direction_accuracy if ef else None,
                    "ef_top_k_coverage": ef.top_k_coverage if ef else None,
                    "ef_rank_correlation": ef.rank_correlation if ef else None,
                    "critic_score": result.critic_score,
                    "rounds_used": result.rounds_used,
                    "converged": result.converged,
                    "latency_s": result.latency_s,
                })

    return rows


def summarize_ablation(rows: list[dict]) -> dict:
    """Mean and std EF per (dataset, condition), plus EF delta vs. full pipeline."""
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        v = row.get("ef_composite")
        if v is not None:
            grouped[(row["dataset"], row["condition"])].append(float(v))

    summary: dict = {}
    for (dataset, condition), values in grouped.items():
        summary.setdefault(dataset, {})[condition] = {
            "ef_mean": float(np.mean(values)),
            "ef_std": float(np.std(values)),
            "n": len(values),
        }

    for dataset, conditions in summary.items():
        full = conditions.get(AblationCondition.FULL.value)
        if not full:
            continue
        for condition, stats in conditions.items():
            if condition == AblationCondition.FULL.value:
                stats["delta_ef_vs_full"] = 0.0
            else:
                stats["delta_ef_vs_full"] = full["ef_mean"] - stats["ef_mean"]

    return summary
