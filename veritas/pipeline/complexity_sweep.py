"""Complexity sweep: accuracy vs. verifiability trade-off for the farrowing case study.

For a given dataset, refits SR at increasing maxsize values and records both
predictive accuracy (r2_test, mae_test) and symex verifiability (c_star,
converged). Used to identify the crossover point where global convergence
begins to drop.

Requires: pip install veritas[local]  (symex + simpactx in the same env)
"""
from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field
from pathlib import Path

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
        f"Missing: {_e}"
    ) from _e

from veritas.pipeline.grouped_split import grouped_train_test_split

# Clients is imported lazily to avoid forcing symex/simpactx at module load time.
# The type is used for annotation only; callers must pass a veritas.pipeline.run_instance.Clients.
from typing import TYPE_CHECKING, Any
if TYPE_CHECKING:
    from veritas.pipeline.run_instance import Clients

BASE_SEED = 0

# Static fieldnames — never derive from rows[0].keys().
SWEEP_CSV_FIELDNAMES = [
    "dataset", "maxsize", "sr_fit_idx", "llm_run_idx", "sr_seed",
    "sr_expression", "sr_complexity", "n_active_features",
    "r2_train", "r2_test", "mae_test",
    "c_star", "converged", "latency_s",
    "delta_c0", "delta_c1", "delta_c2", "delta_c3", "delta_c4",
]

# llm_explanation is free-form text (long, can contain commas/newlines/quotes)
# and is written to its own CSV, keyed by the same identifying columns, so the
# numeric results file stays compact and easy to skim/diff.
EXPLANATION_CSV_FIELDNAMES = [
    "dataset", "maxsize", "sr_fit_idx", "llm_run_idx", "sr_seed",
    "llm_explanation",
]

_EXPLANATION_KEY_FIELDS = EXPLANATION_CSV_FIELDNAMES[:-1]


@dataclass
class SweepConfig:
    maxsize_values: tuple[int, ...] = (10, 15, 20, 25, 30, 40)
    n_sr_fits: int = 5
    n_llm_runs: int = 3
    n_iterations: int = 40
    test_size: float = 0.2
    data_seed: int = 42
    base_seed: int = BASE_SEED
    backend: SRBackend = "pysr"


def run_complexity_sweep(
    spec: DatasetSpec,
    clients: "Any",
    config: SweepConfig | None = None,
    output_csv: str | Path | None = None,
    arrays: "tuple | None" = None,
) -> list[dict]:
    """Run the complexity sweep for one dataset.

    Incrementally writes results after each maxsize value completes so a
    crash does not lose earlier results. Supports --resume: if output_csv
    already exists, maxsize values already present are skipped.

    Numeric/structured results are written to ``output_csv``; the free-form
    ``llm_explanation`` text is written to a companion file next to it
    (``<output_csv stem>_explanations.csv``), keyed by the same
    dataset/maxsize/sr_fit_idx/llm_run_idx/sr_seed columns, so the results
    file stays compact.

    Parameters
    ----------
    arrays:
        Optional pre-loaded ``(X, y, feature_names, groups)`` tuple.  When
        provided, ``load_dataset`` and ``_load_groups`` are skipped — useful
        when the data was already loaded by a higher-level wrapper such as
        :func:`~veritas.pipeline.farrowing.run_farrowing_sweep`.

    Returns all rows (including previously written ones when resuming), each
    with ``llm_explanation`` merged back in for convenience.
    """
    if config is None:
        config = SweepConfig()

    output_csv = Path(output_csv) if output_csv else None
    explanations_csv = _explanations_path(output_csv) if output_csv else None

    # Resume: find already-completed maxsize values.
    completed_maxsizes: set[int] = set()
    existing_rows: list[dict] = []
    if output_csv and output_csv.exists() and output_csv.stat().st_size > 0:
        with open(output_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_rows.append(row)
                try:
                    completed_maxsizes.add(int(row["maxsize"]))
                except (KeyError, ValueError):
                    pass
        if completed_maxsizes:
            print(
                f"  [resume] Skipping maxsize values already in CSV: "
                f"{sorted(completed_maxsizes)}"
            )
        _merge_explanations(existing_rows, explanations_csv)

    # Load dataset once; split is the same for all maxsize values.
    if arrays is not None:
        X, y, feature_names, groups = arrays
    else:
        groups = _load_groups(spec)
        X, y, feature_names = load_dataset(spec, seed=config.data_seed)
    X_train, X_test, y_train, y_test = grouped_train_test_split(
        X, y, groups, test_size=config.test_size, seed=config.data_seed
    )
    tau = adaptive_tau(y_train)
    X_val = sample_uniform_validation_grid(X_train, n=200)

    all_rows: list[dict] = list(existing_rows)

    for maxsize in config.maxsize_values:
        if maxsize in completed_maxsizes:
            continue

        print(f"\n[sweep] maxsize={maxsize}")
        sweep_rows: list[dict] = []

        # Clone spec and override maxsize.
        sweep_spec = _spec_with_maxsize(spec, maxsize)

        for fit_idx in range(config.n_sr_fits):
            sr_seed = config.base_seed + fit_idx * 97
            print(f"  SR fit {fit_idx + 1}/{config.n_sr_fits} (seed={sr_seed}) …")

            try:
                sr = fit_sr(
                    X_train=X_train, y_train=y_train,
                    X_test=X_test, y_test=y_test,
                    spec=sweep_spec, feature_names=feature_names,
                    seed=sr_seed, n_iterations=config.n_iterations,
                    backend=config.backend,
                )
                mae_test = _mae(sr, X_test, y_test, feature_names)
                n_active = _count_active_features(sr.expression_str, feature_names)
            except Exception as exc:
                print(f"    SR fit failed: {exc}")
                for llm_idx in range(config.n_llm_runs):
                    sweep_rows.append(_failed_row(
                        spec.name, maxsize, fit_idx, llm_idx, sr_seed
                    ))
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
                    sweep_rows.append({
                        "dataset": spec.name,
                        "maxsize": maxsize,
                        "sr_fit_idx": fit_idx,
                        "llm_run_idx": llm_idx,
                        "sr_seed": sr_seed,
                        "sr_expression": sr.expression_str,
                        "sr_complexity": sr.complexity,
                        "n_active_features": n_active,
                        "r2_train": sr.r2_train,
                        "r2_test": sr.r2_test,
                        "mae_test": mae_test,
                        "c_star": result.c_star,
                        "converged": result.converged,
                        "latency_s": result.latency_s,
                        "delta_c0": result.delta_c0,
                        "delta_c1": result.delta_c1,
                        "delta_c2": result.delta_c2,
                        "delta_c3": result.delta_c3,
                        "delta_c4": result.delta_c4,
                        "llm_explanation": result.explanation,
                    })
                except Exception as exc:
                    print(f"    LLM run failed: {exc}")
                    row = _failed_row(spec.name, maxsize, fit_idx, llm_idx, sr_seed)
                    row.update({
                        "sr_expression": sr.expression_str,
                        "sr_complexity": sr.complexity,
                        "n_active_features": n_active,
                        "r2_train": sr.r2_train,
                        "r2_test": sr.r2_test,
                        "mae_test": mae_test,
                        "llm_explanation": "",
                    })
                    sweep_rows.append(row)

        all_rows.extend(sweep_rows)

        # Write incrementally after each maxsize: numeric results and free-form
        # LLM explanations go to separate files, joined by the same key columns.
        if output_csv:
            _append_csv(
                [{k: row.get(k, "") for k in SWEEP_CSV_FIELDNAMES} for row in sweep_rows],
                output_csv, SWEEP_CSV_FIELDNAMES,
            )
            print(f"  → written {len(sweep_rows)} rows to {output_csv}")

            _append_csv(
                [{k: row.get(k, "") for k in EXPLANATION_CSV_FIELDNAMES} for row in sweep_rows],
                explanations_csv, EXPLANATION_CSV_FIELDNAMES,
            )
            print(f"  → written {len(sweep_rows)} explanation(s) to {explanations_csv}")

    return all_rows


def run_local_eval_fixed_model(
    spec: DatasetSpec,
    clients: "Any",
    maxsize: int,
    n_instances: int = 20,
    config: SweepConfig | None = None,
) -> list[dict]:
    """Fit one SR model at `maxsize` and run the simpactx local loop on
    `n_instances` held-out instances.

    Isolates local EF from global convergence: the local layer should work
    regardless of whether the global refinement loop converged.

    Returns list of dicts with ef_composite and sub-scores per instance.
    """
    from veritas.http_clients import SimpactxClient
    from veritas.schemas import (
        EFRequest, LocalExplainRequest, PrototypesRequest, SHAPRequest,
    )

    if config is None:
        config = SweepConfig()

    groups = _load_groups(spec)
    X, y, feature_names = load_dataset(spec, seed=config.data_seed)
    X_train, X_test, y_train, y_test = grouped_train_test_split(
        X, y, groups, test_size=config.test_size, seed=config.data_seed
    )
    tau = adaptive_tau(y_train)
    X_val = sample_uniform_validation_grid(X_train, n=200)

    sweep_spec = _spec_with_maxsize(spec, maxsize)
    sr_seed = config.base_seed
    sr = fit_sr(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        spec=sweep_spec, feature_names=feature_names,
        seed=sr_seed, n_iterations=config.n_iterations,
        backend=config.backend,
    )

    # Run the global refinement loop once to get a backbone.
    try:
        ref = refinement_loop(
            sr_result=sr,
            domain_context=spec.domain_context,
            explainer=clients.explainer,
            validator=clients.validator,
            tau=tau,
            X_sample=X_val,
        )
        sr_backbone = ref.explanation if ref.converged else None
    except Exception:
        sr_backbone = None

    simpactx: SimpactxClient = clients.local  # type: ignore[assignment]

    rows: list[dict] = []
    n_eval = min(n_instances, len(X_test))
    for inst_idx in range(n_eval):
        try:
            shap_resp = simpactx.shap(SHAPRequest(
                X_train=X_train.tolist(),
                X_test=X_test.tolist(),
                instance_idx=inst_idx,
                feature_names=feature_names,
            ))
            proto_resp = simpactx.prototypes(PrototypesRequest(
                X_train=X_train.tolist(),
                y_train=y_train.tolist(),
                instance=X_test[inst_idx].tolist(),
                feature_names=feature_names,
                k=3,
            ))
            explain_resp = simpactx.explain(LocalExplainRequest(
                shap_local=shap_resp.local_values,
                feature_names=feature_names,
                domain_context=spec.domain_context,
                instance_values={
                    n: float(X_test[inst_idx][i])
                    for i, n in enumerate(feature_names)
                },
                predicted_value=None,
                sr_explanation=sr_backbone,
                prototypes=proto_resp,
                use_validator=True,
                max_rounds=3,
                top_k=3,
            ))
            ef = explain_resp.ef
            if ef is None:
                ef = simpactx.compute_ef(EFRequest(
                    explanation=explain_resp.explanation,
                    shap_local=shap_resp.local_values,
                    feature_names=feature_names,
                    top_k=3,
                ))
            rows.append({
                "dataset": spec.name,
                "maxsize": maxsize,
                "instance_idx": inst_idx,
                "ef_composite": ef.composite,
                "ef_direction_accuracy": ef.direction_accuracy,
                "ef_top_k_coverage": ef.top_k_coverage,
                "ef_rank_correlation": ef.rank_correlation,
                "converged": explain_resp.converged,
                "rounds_used": explain_resp.rounds_used,
            })
        except Exception as exc:
            rows.append({
                "dataset": spec.name,
                "maxsize": maxsize,
                "instance_idx": inst_idx,
                "ef_composite": float("nan"),
                "ef_direction_accuracy": float("nan"),
                "ef_top_k_coverage": float("nan"),
                "ef_rank_correlation": float("nan"),
                "converged": False,
                "rounds_used": 0,
            })
            print(f"  Instance {inst_idx} failed: {exc}")

    return rows


# ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────

def _load_groups(spec: DatasetSpec) -> "np.ndarray | None":
    """Return group labels if spec.group_column is set, else None."""
    group_col = spec.group_column
    if not group_col:
        return None
    # The spec's csv_path holds the raw data; reload to extract the group column.
    csv_path = spec.csv_path
    if not csv_path:
        return None
    import pandas as pd
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Farrowing data file not found: {csv_path}\n"
            "Place the CSV at the path declared in config/dataset_specs.yaml."
        )
    if group_col not in df.columns:
        raise ValueError(
            f"group_column '{group_col}' not found in {csv_path}. "
            f"Available columns: {list(df.columns)}"
        )
    return df[group_col].values


def _spec_with_maxsize(spec: "Any", maxsize: int) -> "Any":
    """Return a copy of spec with pysr_maxsize overridden."""
    import copy
    # Try Pydantic model_copy first (avoids reconstructing from dict).
    if callable(getattr(spec, "model_copy", None)):
        try:
            return spec.model_copy(update={"pysr_maxsize": maxsize})
        except Exception:
            pass
    # Fall back to shallow copy + attribute override (plain dataclass or stub).
    new_spec = copy.copy(spec)
    new_spec.pysr_maxsize = maxsize
    return new_spec


def _mae(sr, X_test: np.ndarray, y_test: np.ndarray, feature_names: list[str]) -> float:
    try:
        from symex.sr.expression import evaluate_expr
        y_pred = evaluate_expr(sr.sympy_expr, X_test, feature_names)
        return float(np.mean(np.abs(y_pred - y_test)))
    except Exception:
        return float("nan")


def _count_active_features(expression_str: str, feature_names: list[str]) -> int:
    return sum(1 for f in feature_names if f in expression_str)


def _failed_row(dataset: str, maxsize: int, fit_idx: int, llm_idx: int,
                sr_seed: int) -> dict:
    return {
        "dataset": dataset,
        "maxsize": maxsize,
        "sr_fit_idx": fit_idx,
        "llm_run_idx": llm_idx,
        "sr_seed": sr_seed,
        "sr_expression": "",
        "sr_complexity": -1,
        "n_active_features": -1,
        "r2_train": float("nan"),
        "r2_test": float("nan"),
        "mae_test": float("nan"),
        "c_star": -1,
        "converged": False,
        "latency_s": 0.0,
        "delta_c0": -1.0,
        "delta_c1": -1.0,
        "delta_c2": -1.0,
        "delta_c3": -1.0,
        "delta_c4": -1.0,
        "llm_explanation": "",
    }


def _append_csv(rows: list[dict], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _explanations_path(output_csv: Path) -> Path:
    return output_csv.with_name(f"{output_csv.stem}_explanations{output_csv.suffix}")


def _merge_explanations(existing_rows: list[dict], explanations_csv: "Path | None") -> None:
    """Merge llm_explanation from the companion file back into resumed rows in place."""
    for row in existing_rows:
        row.setdefault("llm_explanation", "")

    if not explanations_csv or not explanations_csv.exists() or explanations_csv.stat().st_size == 0:
        return

    with open(explanations_csv, newline="", encoding="utf-8") as f:
        by_key = {
            tuple(erow.get(k) for k in _EXPLANATION_KEY_FIELDS): erow.get("llm_explanation", "")
            for erow in csv.DictReader(f)
        }

    for row in existing_rows:
        key = tuple(row.get(k) for k in _EXPLANATION_KEY_FIELDS)
        row["llm_explanation"] = by_key.get(key, "")