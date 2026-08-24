"""Ablation study (paper Table 4).

Conditions:
  1. full          — complete SIMPACT-X pipeline (EF gate + multi-round)
  2. no_validator  — EF gate removed (EF still computed post-hoc for reporting)
  3. single_pass   — regeneration loop limited to 1 round (no retry)
  4. no_bridge     — same as full but sr_explanation forced to None;
                     only runs on instances where sr_converged==True so the
                     presence/absence of the backbone is experimentally varied.

Every agent must earn its place empirically: report the EF delta attributable
to each component, with mean and std over n_repeats runs per condition.

The condition-running logic (run_ablation, run_bridge_ablation,
summarize_ablation) uses simpactx via HTTP only — no direct simpactx Python
imports. run_dataset_ablation, the CLI-facing entry point that actually
builds ExplanationTasks from a dataset, imports symex directly for SR
fitting and the global refinement loop (the same pattern already used by
benchmark.py/full_benchmark.py) — it still reaches simpactx exclusively
through the HTTP client, since SHAP/prototypes/explain/EF must run against
the deployed simpactx-api service either way.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    from symex.explanation.refinement_loop import (
        refinement_loop,
        sample_uniform_validation_grid,
    )
    from symex.sr.dataset_spec import DatasetSpec
    from symex.sr.expression import adaptive_tau, evaluate_expr
    from symex.sr.fitter import SRBackend, fit_sr, load_dataset
except ImportError as _e:
    raise ImportError(
        "veritas[local] requires symex to be installed.\n"
        f"Missing: {_e}"
    ) from _e

from veritas.http_clients import SimpactxClient
from veritas.pipeline.grouped_split import grouped_train_test_split, load_groups
from veritas.schemas import (
    EFRequest,
    EFResponse,
    LocalExplainRequest,
    PrototypesRequest,
    PrototypeItem,
    SHAPRequest,
)

if TYPE_CHECKING:
    from veritas.pipeline.run_instance import Clients

# Mirrors simpactx defaults — kept here so veritas does not import simpactx.
EF_THRESHOLD: float = 0.7
MAX_ROUNDS: int = 3


class AblationCondition(str, Enum):
    FULL = "full"
    NO_VALIDATOR = "no_validator"
    SINGLE_PASS = "single_pass"
    NO_BRIDGE = "no_bridge"


@dataclass(frozen=True)
class AblationSettings:
    use_validator: bool
    max_rounds: int
    force_no_bridge: bool = False


_SETTINGS: dict[AblationCondition, AblationSettings] = {
    AblationCondition.FULL:         AblationSettings(True,  MAX_ROUNDS, False),
    AblationCondition.NO_VALIDATOR: AblationSettings(False, MAX_ROUNDS, False),
    AblationCondition.SINGLE_PASS:  AblationSettings(True,  1,          False),
    AblationCondition.NO_BRIDGE:    AblationSettings(True,  MAX_ROUNDS, True),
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
    sr_fit_idx: int = 0
    sr_converged: bool = False
    prototypes: list[PrototypeItem] = field(default_factory=list)
    top_k: int = 3


# Static fieldnames — never derive from rows[0].keys() (see claude.md).
ABLATION_CSV_FIELDNAMES = [
    "dataset", "sr_fit_idx", "condition", "repeat_idx", "instance_idx",
    "bridge_used",
    "ef_composite", "ef_direction_accuracy", "ef_top_k_coverage",
    "ef_rank_correlation", "rounds_used", "converged",
    "latency_s", "error_message",
]


def run_ablation(
    tasks: list[ExplanationTask],
    client: SimpactxClient,
    conditions: list[AblationCondition] | None = None,
    n_repeats: int = 5,
) -> list[dict]:
    """Run all conditions x repeats for every task via simpactx HTTP API.

    NO_BRIDGE is automatically skipped for tasks where sr_converged==False
    (there is no backbone to withhold, so the comparison carries no
    information). A log line reports how many instances were skipped.

    For NO_VALIDATOR, EF is not used as a gate but is always computed
    post-hoc via POST /ef for reporting.
    """
    if conditions is None:
        conditions = list(AblationCondition)

    rows: list[dict] = []
    no_bridge_skipped = 0

    for task in tasks:
        for condition in conditions:
            settings = settings_for(condition)

            # NO_BRIDGE only makes sense when the backbone exists to be withheld.
            if condition is AblationCondition.NO_BRIDGE and not task.sr_converged:
                no_bridge_skipped += 1
                continue

            # Determine the backbone to pass for this condition.
            sr_explanation = None if settings.force_no_bridge else task.sr_explanation
            bridge_used = sr_explanation is not None

            for repeat_idx in range(n_repeats):
                req = LocalExplainRequest(
                    shap_local=task.shap_local,
                    feature_names=task.feature_names,
                    domain_context=task.domain_context,
                    instance_values=task.instance_values or {},
                    predicted_value=task.predicted_value,
                    sr_explanation=sr_explanation,
                    prototypes=task.prototypes,
                    use_validator=settings.use_validator,
                    max_rounds=settings.max_rounds,
                    top_k=task.top_k,
                )

                try:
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
                        "sr_fit_idx": task.sr_fit_idx,
                        "condition": condition.value,
                        "repeat_idx": repeat_idx,
                        "instance_idx": task.instance_idx,
                        "bridge_used": bridge_used,
                        "ef_composite": ef.composite if ef else None,
                        "ef_direction_accuracy": ef.direction_accuracy if ef else None,
                        "ef_top_k_coverage": ef.top_k_coverage if ef else None,
                        "ef_rank_correlation": ef.rank_correlation if ef else None,
                        "rounds_used": result.rounds_used,
                        "converged": result.converged,
                        "latency_s": result.latency_s,
                        "error_message": "",
                    })
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    print(
                        f"    [{condition.value}] dataset={task.dataset} "
                        f"instance={task.instance_idx} repeat={repeat_idx} failed: {error}"
                    )
                    rows.append({
                        "dataset": task.dataset,
                        "sr_fit_idx": task.sr_fit_idx,
                        "condition": condition.value,
                        "repeat_idx": repeat_idx,
                        "instance_idx": task.instance_idx,
                        "bridge_used": bridge_used,
                        "ef_composite": None,
                        "ef_direction_accuracy": None,
                        "ef_top_k_coverage": None,
                        "ef_rank_correlation": None,
                        "rounds_used": 0,
                        "converged": False,
                        "latency_s": 0.0,
                        "error_message": error,
                    })

    if no_bridge_skipped:
        print(
            f"  [NO_BRIDGE] Skipped {no_bridge_skipped} instance(s) where "
            f"sr_converged==False — no backbone to withhold."
        )

    return rows


def run_bridge_ablation(
    tasks: list[ExplanationTask],
    client: SimpactxClient,
    n_repeats: int = 5,
) -> list[dict]:
    """Run FULL and NO_BRIDGE on the same sr_converged==True instance set.

    Filters tasks to only those where sr_converged==True, then runs both
    conditions so every (dataset, sr_fit_idx, instance_idx, repeat_idx) tuple
    has a paired FULL and NO_BRIDGE row suitable for a signed-rank test.
    """
    converged_tasks = [t for t in tasks if t.sr_converged]
    n_skipped = len(tasks) - len(converged_tasks)
    if n_skipped:
        print(
            f"  [bridge ablation] Skipped {n_skipped} instance(s) with "
            f"sr_converged==False — kept {len(converged_tasks)} for paired comparison."
        )
    return run_ablation(
        converged_tasks,
        client,
        conditions=[AblationCondition.FULL, AblationCondition.NO_BRIDGE],
        n_repeats=n_repeats,
    )


def summarize_ablation(rows: list[dict]) -> dict:
    """Mean and std EF per (dataset, condition), plus EF delta vs. full pipeline.

    Also computes a paired FULL vs NO_BRIDGE analysis via Wilcoxon signed-rank
    test on rows that share (dataset, sr_fit_idx, instance_idx, repeat_idx).
    The unpaired summary for all other conditions is unchanged.
    """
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

    # Paired FULL vs NO_BRIDGE analysis.
    summary["_bridge_paired"] = _paired_bridge_analysis(rows)

    return summary


def _paired_bridge_analysis(rows: list[dict]) -> dict:
    """Join FULL and NO_BRIDGE rows on (dataset, sr_fit_idx, instance_idx,
    repeat_idx) and compute mean paired delta + Wilcoxon p-value."""
    from scipy.stats import wilcoxon

    full_index: dict[tuple, float] = {}
    bridge_index: dict[tuple, float] = {}

    for row in rows:
        ef = row.get("ef_composite")
        if ef is None:
            continue
        key = (
            row.get("dataset", ""),
            row.get("sr_fit_idx", 0),
            row.get("instance_idx", 0),
            row.get("repeat_idx", 0),
        )
        cond = row.get("condition")
        if cond == AblationCondition.FULL.value:
            full_index[key] = float(ef)
        elif cond == AblationCondition.NO_BRIDGE.value:
            bridge_index[key] = float(ef)

    shared_keys = sorted(set(full_index) & set(bridge_index))
    n_pairs = len(shared_keys)

    if n_pairs == 0:
        return {"n_pairs": 0, "delta_ef_mean": None, "p_value": None, "by_dataset": {}}

    diffs = np.array([full_index[k] - bridge_index[k] for k in shared_keys])
    delta_ef_mean = float(diffs.mean())

    try:
        stat, p_value = wilcoxon(diffs)
        p_value = float(p_value)
    except ValueError:
        # All differences are zero — wilcoxon raises when all diffs are 0.
        p_value = 1.0

    # Per-dataset breakdown.
    by_dataset: dict[str, dict] = {}
    datasets = sorted({k[0] for k in shared_keys})
    for ds in datasets:
        ds_diffs = np.array([
            full_index[k] - bridge_index[k]
            for k in shared_keys if k[0] == ds
        ])
        try:
            _, ds_p = wilcoxon(ds_diffs)
            ds_p = float(ds_p)
        except ValueError:
            ds_p = 1.0
        by_dataset[ds] = {
            "n_pairs": len(ds_diffs),
            "delta_ef_mean": float(ds_diffs.mean()),
            "p_value": ds_p,
        }

    return {
        "n_pairs": n_pairs,
        "delta_ef_mean": delta_ef_mean,
        "p_value": p_value,
        "by_dataset": by_dataset,
    }


# ── CLI-facing orchestration: build tasks from a real dataset and run everything ─────

@dataclass
class AblationRunConfig:
    n_sr_fits: int = 1
    n_instances: int = 10
    n_repeats: int = 5
    n_iterations: int = 40
    test_size: float = 0.2
    data_seed: int = 42
    base_seed: int = 0
    backend: SRBackend = "pysr"
    top_k_shap: int = 3
    conditions: list[AblationCondition] | None = None  # None = all four


def run_dataset_ablation(
    spec: "DatasetSpec",
    symex_clients: "Clients",
    simpactx_client: SimpactxClient,
    config: AblationRunConfig | None = None,
) -> list[dict]:
    """CLI entry point: load spec's data, fit SR, run the symex global
    refinement loop once per SR fit to get the sr_explanation backbone,
    build one ExplanationTask per test instance (via the simpactx-api HTTP
    service for SHAP/prototypes), and run every ablation condition x
    n_repeats through run_ablation().

    Mirrors the load/split/fit structure and error handling shape of
    full_benchmark.run_full_benchmark: a dataset that fails to load, or an
    SR fit that fails, produces one visible error row (error_message
    populated) instead of raising and losing every row already collected
    for datasets processed earlier in a --dataset all run.
    """
    if config is None:
        config = AblationRunConfig()
    conditions = config.conditions if config.conditions is not None else list(AblationCondition)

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
        return [_error_row(spec.name, 0, error)]

    all_rows: list[dict] = []

    for fit_idx in range(config.n_sr_fits):
        sr_seed = config.base_seed + fit_idx * 97
        print(f"  SR fit {fit_idx + 1}/{config.n_sr_fits} (seed={sr_seed}) …")

        try:
            sr = fit_sr(
                X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
                spec=spec, feature_names=feature_names,
                seed=sr_seed, n_iterations=config.n_iterations, backend=config.backend,
            )
            print("    Running global refinement loop for the SR backbone …")
            ref = refinement_loop(
                sr_result=sr, domain_context=spec.domain_context,
                explainer=symex_clients.explainer, validator=symex_clients.validator,
                tau=tau, X_sample=X_val,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"    SR fit / refinement failed: {error}")
            all_rows.append(_error_row(spec.name, fit_idx, error))
            continue

        # Only pass the backbone when it's actually numerically faithful —
        # matches full_benchmark.py's sr_explanation_backbone logic.
        sr_explanation = ref.explanation if ref.converged else None

        tasks: list[ExplanationTask] = []
        for inst_idx in range(n_instances):
            print(f"    Building task for instance {inst_idx + 1}/{n_instances} …")
            try:
                shap_resp = simpactx_client.shap(SHAPRequest(
                    expression_str=sr.expression_str,
                    feature_names=feature_names,
                    X_train=X_train.tolist(), X_test=X_test.tolist(),
                    instance_idx=inst_idx,
                ))
                proto_resp = simpactx_client.prototypes(PrototypesRequest(
                    X_train=X_train.tolist(), y_train=y_train.tolist(),
                    instance=X_test[inst_idx].tolist(), feature_names=feature_names,
                    k=3, shap_local=shap_resp.local_values,
                ))
                predicted_value = float(
                    evaluate_expr(sr.sympy_expr, X_test[[inst_idx]], feature_names)[0]
                )
                instance_values = {
                    name: float(X_test[inst_idx][i]) for i, name in enumerate(feature_names)
                }
                tasks.append(ExplanationTask(
                    dataset=spec.name, instance_idx=inst_idx,
                    shap_local=shap_resp.local_values, feature_names=feature_names,
                    domain_context=spec.domain_context,
                    instance_values=instance_values, predicted_value=predicted_value,
                    sr_explanation=sr_explanation, sr_fit_idx=fit_idx,
                    sr_converged=ref.converged, prototypes=proto_resp,
                    top_k=config.top_k_shap,
                ))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"    Instance {inst_idx} SHAP/prototypes failed: {error}")
                all_rows.append(_error_row(spec.name, fit_idx, error, instance_idx=inst_idx))

        if tasks:
            all_rows.extend(run_ablation(tasks, simpactx_client, conditions, config.n_repeats))

    return all_rows


def _error_row(dataset: str, fit_idx: int, error: str, instance_idx: int = -1) -> dict:
    return {
        "dataset": dataset, "sr_fit_idx": fit_idx, "condition": "", "repeat_idx": -1,
        "instance_idx": instance_idx, "bridge_used": False,
        "ef_composite": None, "ef_direction_accuracy": None, "ef_top_k_coverage": None,
        "ef_rank_correlation": None, "rounds_used": 0, "converged": False,
        "latency_s": 0.0, "error_message": error,
    }


# ── CSV I/O ────────────────────────────────────────────────────────────────────

def write_ablation_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def append_ablation_csv(rows: list[dict], path: str | Path) -> None:
    """Append rows, writing the header only if the file is new/empty.

    Used to write results incrementally per dataset (e.g. --dataset all) so
    a later failure doesn't lose rows already written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def read_ablation_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_ablation_summary_csv(summary: dict, path: str | Path) -> Path:
    """Flatten summarize_ablation()'s nested dict into a CSV: one row per
    (dataset, condition), skipping the special "_bridge_paired" key."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "condition", "ef_mean", "ef_std", "n", "delta_ef_vs_full"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dataset, conditions in summary.items():
            if dataset == "_bridge_paired":
                continue
            for condition, stats in conditions.items():
                writer.writerow({
                    "dataset": dataset,
                    "condition": condition,
                    "ef_mean": stats["ef_mean"],
                    "ef_std": stats["ef_std"],
                    "n": stats["n"],
                    "delta_ef_vs_full": stats.get("delta_ef_vs_full", ""),
                })
    return path


_CONDITION_LABELS = {
    "full": "FULL",
    "no_validator": r"NO\_VALIDATOR",
    "single_pass": r"SINGLE\_PASS",
    "no_bridge": r"NO\_BRIDGE",
}
_CONDITION_ORDER = ["full", "no_validator", "single_pass", "no_bridge"]


def write_ablation_latex_table(
    summary: dict,
    path: str | Path,
    caption: str = "Ablation study: mean Explanation Fidelity (EF) per condition.",
    label: str = "tab:ablation",
) -> Path:
    """Render summarize_ablation()'s output as a ready-to-\\input{} LaTeX
    table (paper Table 4 format): one row per dataset x condition, with EF
    mean +/- std and the delta vs. FULL. The paired FULL vs NO_BRIDGE
    Wilcoxon result (if present) is appended as a trailing comment.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    datasets = sorted(d for d in summary if d != "_bridge_paired")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Dataset & Condition & EF (mean $\pm$ std) & $n$ & $\Delta$EF vs.\ FULL \\",
        r"\midrule",
    ]
    for dataset in datasets:
        conditions = summary[dataset]
        dataset_tex = dataset.replace("_", r"\_")
        for condition in _CONDITION_ORDER:
            stats = conditions.get(condition)
            if stats is None:
                continue
            label_str = _CONDITION_LABELS.get(condition, condition)
            delta = stats.get("delta_ef_vs_full", 0.0)
            delta_str = "--" if condition == "full" else f"{delta:+.3f}"
            lines.append(
                f"{dataset_tex} & {label_str} & "
                f"{stats['ef_mean']:.3f} $\\pm$ {stats['ef_std']:.3f} & "
                f"{stats['n']} & {delta_str} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
        "",
    ]

    bp = summary.get("_bridge_paired")
    if bp and bp.get("n_pairs"):
        p = bp["p_value"]
        p_str = "< 0.001" if p is not None and p < 0.001 else (f"{p:.3f}" if p is not None else "n/a")
        lines.append(
            f"% Paired FULL vs NO_BRIDGE (Wilcoxon signed-rank): "
            f"n={bp['n_pairs']}, mean delta EF={bp['delta_ef_mean']:.3f}, p={p_str}"
        )

    path.write_text("\n".join(lines), encoding="utf-8")
    return path