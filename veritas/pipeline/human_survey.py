"""Human evaluation survey framework (paper: Fig nature-3, EF vs. human rating).

`veritas figures --human-csv <path>` already expects a CSV of
`dataset, ef_composite, human_rating` rows -- but nothing in this codebase
produced that CSV, because the standard benchmark pipelines (benchmark.py,
full_benchmark.py, simpactx_eval.py) only ever persist *metrics* (R^2, EF, MF),
never the actual formula/explanation/prediction text a human rater needs to read.

This module closes that gap in two phases:

  1. `run_survey_candidates()` runs the full pipeline (one SR fit + the symex
     global refinement loop for the backbone, then SHAP -> prototypes -> the
     SIMPACT-X local explanation loop for several test instances) for one
     dataset, and returns a *rich* row per instance -- formula, both
     explanation texts, predicted value, and ground truth -- not just scores.
     `select_survey_items()` then keeps only the well-performing fits: no
     error, both the global and local loops converged, ranked by EF composite,
     top `n_per_dataset` kept per dataset.

  2. Three exporters turn the selected items into an actual rater-facing
     survey: a neutral CSV (the source of truth), a Qualtrics "Advanced
     Format" .txt file, and a Google Apps Script that builds a Google Form
     (Google Forms has no bulk CSV importer, so a script is the practical
     bulk-creation path). `merge_survey_responses()` later joins collected
     ratings back onto the exported items by `item_id` and produces the
     `dataset, ef_composite, human_rating` rows Fig nature-3 needs.

Requires: pip install veritas[local]   (same as benchmark-full / evaluate-simpactx)
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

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
    from simpactx.impact.prototypes import find_prototypes
    from simpactx.impact.shap_calculator import compute_shap
except ImportError as _e:
    raise ImportError(
        "veritas[local] requires symex and simpactx to be installed.\n"
        "Run: pip install 'veritas[local]'\n"
        f"Missing: {_e}"
    ) from _e

from veritas.pipeline.grouped_split import grouped_train_test_split, load_groups

if TYPE_CHECKING:
    from veritas.pipeline.run_instance import Clients


# ── Phase 1: run the pipeline and keep the rich, well-performing rows ──────────

@dataclass
class SurveyCandidateConfig:
    n_sr_fits: int = 1
    n_instances: int = 10
    n_iterations: int = 40
    test_size: float = 0.2
    data_seed: int = 42
    base_seed: int = 0
    backend: SRBackend = "pysr"
    top_k_shap: int = 3
    local_max_rounds: int = 3
    n_prototypes: int = 3


# Static fieldnames -- never derive from rows[0].keys() (see claude.md).
CANDIDATE_CSV_FIELDNAMES = [
    "dataset", "sr_fit_idx", "instance_idx", "domain_context",
    "sr_expression", "sr_r2_test", "sr_complexity",
    "sr_explanation", "c_star", "sr_converged",
    "feature_names", "instance_values", "predicted_value", "target_value",
    "local_explanation", "local_converged", "local_rounds_used", "local_latency_s",
    "ef_composite", "ef_direction_accuracy", "ef_top_k_coverage", "ef_rank_correlation",
    "error_message",
]


def run_survey_candidates(
    spec: "DatasetSpec",
    clients: "Clients",
    config: SurveyCandidateConfig | None = None,
) -> list[dict]:
    """Run the full pipeline for one dataset and return one rich row per
    (sr_fit_idx, instance_idx). A single SR fit is enough by default --
    "based on fits we made" means selecting good instances from a fit that
    already exists, not sweeping many fits for variance the way benchmark.py
    does.

    Mirrors the load/split/fit/error-row structure of
    full_benchmark.run_full_benchmark (grouped splitting, error_message rows
    on failure so one bad instance or dataset never loses rows already
    collected), but keeps the actual explanation text and target value instead
    of only aggregate metrics.
    """
    if config is None:
        config = SurveyCandidateConfig()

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
        return [_error_row(spec.name, 0, -1, spec.domain_context, error)]

    rows: list[dict] = []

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
                explainer=clients.explainer, validator=clients.validator,
                tau=tau, X_sample=X_val,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"    SR fit / refinement failed: {error}")
            rows.append(_error_row(spec.name, fit_idx, -1, spec.domain_context, error))
            continue

        sr_explanation_backbone = ref.explanation if ref.converged else None

        def predict_fn(X: np.ndarray, _sr=sr) -> np.ndarray:
            return evaluate_expr(_sr.sympy_expr, X, feature_names)

        for inst_idx in range(n_instances):
            print(f"    Instance {inst_idx + 1}/{n_instances} …")
            try:
                shap_result = compute_shap(
                    predict_fn=predict_fn, X_train=X_train, X_test=X_test,
                    instance_idx=inst_idx, feature_names=feature_names,
                )
                instance_vec = X_test[inst_idx]
                prototypes = find_prototypes(
                    X_train=X_train, y_train=y_train, instance=instance_vec,
                    feature_names=feature_names, k=config.n_prototypes,
                )
                predicted_value = float(predict_fn(X_test[[inst_idx]])[0])
                instance_values = {
                    name: float(instance_vec[i]) for i, name in enumerate(feature_names)
                }
                local = regeneration_loop(
                    shap_local=shap_result.local_values, feature_names=feature_names,
                    domain_context=spec.domain_context, explainer=clients.local,
                    instance_values=instance_values, predicted_value=predicted_value,
                    use_validator=True, max_rounds=config.local_max_rounds,
                    top_k=config.top_k_shap, sr_explanation=sr_explanation_backbone,
                    prototypes=prototypes,
                )
                ef = local.ef
                rows.append({
                    "dataset": spec.name, "sr_fit_idx": fit_idx, "instance_idx": inst_idx,
                    "domain_context": spec.domain_context,
                    "sr_expression": sr.expression_str, "sr_r2_test": sr.r2_test,
                    "sr_complexity": sr.complexity,
                    "sr_explanation": ref.explanation, "c_star": ref.c_star,
                    "sr_converged": ref.converged,
                    "feature_names": json.dumps(feature_names),
                    "instance_values": json.dumps(instance_values),
                    "predicted_value": predicted_value,
                    "target_value": float(y_test[inst_idx]),
                    "local_explanation": local.explanation,
                    "local_converged": local.converged,
                    "local_rounds_used": local.rounds_used,
                    "local_latency_s": local.latency_s,
                    "ef_composite": ef.composite if ef else float("nan"),
                    "ef_direction_accuracy": ef.direction_accuracy if ef else float("nan"),
                    "ef_top_k_coverage": ef.top_k_coverage if ef else float("nan"),
                    "ef_rank_correlation": ef.rank_correlation if ef else float("nan"),
                    "error_message": "",
                })
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"    Instance {inst_idx} failed: {error}")
                rows.append(_error_row(
                    spec.name, fit_idx, inst_idx, spec.domain_context, error,
                    sr_expression=sr.expression_str,
                ))

    return rows


def _error_row(dataset, fit_idx, inst_idx, domain_context, error, sr_expression="") -> dict:
    return {
        "dataset": dataset, "sr_fit_idx": fit_idx, "instance_idx": inst_idx,
        "domain_context": domain_context,
        "sr_expression": sr_expression, "sr_r2_test": float("nan"), "sr_complexity": -1,
        "sr_explanation": "", "c_star": -1, "sr_converged": False,
        "feature_names": "[]", "instance_values": "{}",
        "predicted_value": float("nan"), "target_value": float("nan"),
        "local_explanation": "", "local_converged": False, "local_rounds_used": 0,
        "local_latency_s": 0.0,
        "ef_composite": float("nan"), "ef_direction_accuracy": float("nan"),
        "ef_top_k_coverage": float("nan"), "ef_rank_correlation": float("nan"),
        "error_message": error,
    }


def write_candidates_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CANDIDATE_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return path


def append_candidates_csv(rows: list[dict], path: str | Path) -> None:
    """Append rows, writing the header only if the file is new/empty -- used to
    write results incrementally per dataset so a later failure (e.g. --dataset
    all) doesn't lose rows already written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CANDIDATE_CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def read_candidates_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["sr_fit_idx"] = int(row["sr_fit_idx"])
        row["instance_idx"] = int(row["instance_idx"])
        row["sr_converged"] = row["sr_converged"] in ("True", "true", "1")
        row["local_converged"] = row["local_converged"] in ("True", "true", "1")
        for key in ("sr_r2_test", "predicted_value", "target_value",
                    "ef_composite", "ef_direction_accuracy",
                    "ef_top_k_coverage", "ef_rank_correlation"):
            row[key] = _safe_float(row[key])
    return rows


def _safe_float(val) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


# ── Phase 1b: select the well-performing instances to actually survey ─────────

@dataclass
class SurveyItem:
    item_id: str
    dataset: str
    sr_fit_idx: int
    instance_idx: int
    domain_context: str
    sr_expression: str
    sr_explanation: str
    instance_values: dict[str, float]
    predicted_value: float
    target_value: float
    local_explanation: str
    ef_composite: float   # kept for the later merge step; do not show to raters


def select_survey_items(rows: list[dict], n_per_dataset: int = 3) -> list[SurveyItem]:
    """Keep only well-performing fits: no error, both the global (symex) and
    local (SIMPACT-X) loops converged, then rank by EF composite and keep the
    top `n_per_dataset` per dataset.

    The survey is deliberately built only from fits that worked -- it measures
    whether raters trust *good* explanations, not whether they can spot a
    crashed or unconverged one (a different, easier question).
    """
    by_dataset: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("error_message"):
            continue
        if not row.get("sr_converged") or not row.get("local_converged"):
            continue
        ef = row.get("ef_composite")
        if ef is None or (isinstance(ef, float) and math.isnan(ef)):
            continue
        by_dataset.setdefault(row["dataset"], []).append(row)

    items: list[SurveyItem] = []
    for dataset in sorted(by_dataset):
        best = sorted(by_dataset[dataset], key=lambda r: r["ef_composite"], reverse=True)
        for row in best[:n_per_dataset]:
            instance_values = row["instance_values"]
            if isinstance(instance_values, str):
                instance_values = json.loads(instance_values)
            item_id = f"{dataset}_fit{row['sr_fit_idx']}_inst{row['instance_idx']}"
            items.append(SurveyItem(
                item_id=item_id, dataset=dataset,
                sr_fit_idx=row["sr_fit_idx"], instance_idx=row["instance_idx"],
                domain_context=row["domain_context"], sr_expression=row["sr_expression"],
                sr_explanation=row["sr_explanation"], instance_values=instance_values,
                predicted_value=row["predicted_value"], target_value=row["target_value"],
                local_explanation=row["local_explanation"], ef_composite=row["ef_composite"],
            ))
    return items


# ── Phase 2: export the selected items as an actual survey ────────────────────

RATING_QUESTION = (
    "How well does this explanation match the model's prediction and the "
    "underlying formula? (1 = not at all, 5 = completely)"
)

SURVEY_CSV_FIELDNAMES = [
    "item_id", "dataset", "sr_fit_idx", "instance_idx", "domain_context",
    "sr_expression", "sr_explanation", "instance_values", "predicted_value",
    "target_value", "local_explanation", "question", "ef_composite",
]


def write_survey_csv(items: list[SurveyItem], path: str | Path) -> Path:
    """The neutral, platform-agnostic survey source of truth. `ef_composite`
    and `target_value` are kept here for bookkeeping and the later merge step
    -- do not surface them to raters when importing into a survey tool, since
    they would reveal the "right answer" and bias the rating."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SURVEY_CSV_FIELDNAMES)
        writer.writeheader()
        for item in items:
            writer.writerow({
                "item_id": item.item_id, "dataset": item.dataset,
                "sr_fit_idx": item.sr_fit_idx, "instance_idx": item.instance_idx,
                "domain_context": item.domain_context,
                "sr_expression": item.sr_expression, "sr_explanation": item.sr_explanation,
                "instance_values": json.dumps(item.instance_values),
                "predicted_value": item.predicted_value, "target_value": item.target_value,
                "local_explanation": item.local_explanation, "question": RATING_QUESTION,
                "ef_composite": item.ef_composite,
            })
    return path


def read_survey_csv(path: str | Path) -> list[SurveyItem]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = []
    for row in rows:
        items.append(SurveyItem(
            item_id=row["item_id"], dataset=row["dataset"],
            sr_fit_idx=int(row["sr_fit_idx"]), instance_idx=int(row["instance_idx"]),
            domain_context=row["domain_context"], sr_expression=row["sr_expression"],
            sr_explanation=row["sr_explanation"],
            instance_values=json.loads(row["instance_values"]),
            predicted_value=_safe_float(row["predicted_value"]),
            target_value=_safe_float(row["target_value"]),
            local_explanation=row["local_explanation"],
            ef_composite=_safe_float(row["ef_composite"]),
        ))
    return items


def _render_item_text(item: SurveyItem) -> str:
    inst_str = ", ".join(f"{k} = {v:.3g}" for k, v in item.instance_values.items())
    return (
        f"Dataset context: {item.domain_context.strip()}\n\n"
        f"Model formula (discovered by symbolic regression):\n  {item.sr_expression}\n\n"
        f"Global explanation of the formula:\n  {item.sr_explanation}\n\n"
        f"This instance: {inst_str}\n"
        f"Model's predicted value: {item.predicted_value:.3g}\n\n"
        f"Explanation for this specific prediction:\n  {item.local_explanation}"
    )


def write_survey_text_preview(items: list[SurveyItem], path: str | Path) -> Path:
    """Plain-text rendering of every item exactly as a rater would read it
    (no ef_composite/target_value) -- useful for eyeballing the survey content
    before importing it into Qualtrics or generating the Google Form."""
    blocks = []
    for item in items:
        blocks.append(f"=== {item.item_id} ===\n{_render_item_text(item)}\n\n{RATING_QUESTION}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return path


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _render_item_html(item: SurveyItem) -> str:
    inst_str = ", ".join(f"{k} = {v:.3g}" for k, v in item.instance_values.items())
    return (
        f"<b>Dataset context:</b> {_escape_html(item.domain_context.strip())}<br><br>"
        f"<b>Model formula (symbolic regression):</b><br>{_escape_html(item.sr_expression)}<br><br>"
        f"<b>Global explanation of the formula:</b><br>{_escape_html(item.sr_explanation)}<br><br>"
        f"<b>This instance:</b> {_escape_html(inst_str)}<br>"
        f"<b>Model's predicted value:</b> {item.predicted_value:.3g}<br><br>"
        f"<b>Explanation for this specific prediction:</b><br>{_escape_html(item.local_explanation)}"
    )


def write_qualtrics_advanced_format(items: list[SurveyItem], path: str | Path) -> Path:
    """Qualtrics "Advanced Format" .txt import file: one Block per item, with a
    descriptive-text question (the formula/explanations/prediction) followed by
    a 5-point single-answer multiple-choice rating question.

    Best-effort against Qualtrics's documented Advanced Format syntax -- it
    could not be verified against a live Qualtrics import in this environment,
    and Qualtrics has revised importer details before. Before a real study,
    do a small test import (Qualtrics: Tools > Import/Export > Import Survey >
    From a File > Advanced Format) and fix up anything the importer flags.
    """
    lines = ["[[AdvancedFormat]]", ""]
    for item in items:
        block_name = item.item_id.replace(" ", "_")
        lines += [
            f"[[Block:{block_name}]]",
            "",
            "[[Question:DB]]",
            _render_item_html(item),
            "",
            "[[Question:MC:SingleAnswer:Horizontal]]",
            RATING_QUESTION,
            "[[Choices]]",
            "1 - Not at all",
            "2",
            "3",
            "4",
            "5 - Completely",
            "",
        ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_google_forms_script(
    items: list[SurveyItem],
    path: str | Path,
    title: str = "VERITAS Explanation Quality Survey",
) -> Path:
    """Generates a Google Apps Script (.gs) that builds a Google Form via
    FormApp. Google Forms has no bulk CSV/JSON importer, so a script that
    creates the form programmatically is the practical bulk-creation path.

    Usage: script.google.com -> New project -> paste this file's contents ->
    run buildSurvey() -> authorize when prompted -> the new Form appears in
    your Drive (edit + published URLs are also logged to the Apps Script
    console). Verify the generated form once before a real study -- this was
    written against the documented FormApp API but not run against a live
    Apps Script project in this environment.
    """
    items_payload = [
        {
            "item_id": it.item_id, "dataset": it.dataset,
            "domain_context": it.domain_context, "sr_expression": it.sr_expression,
            "sr_explanation": it.sr_explanation, "instance_values": it.instance_values,
            "predicted_value": it.predicted_value, "local_explanation": it.local_explanation,
        }
        for it in items
    ]
    script = f"""\
// Generated by veritas.pipeline.human_survey.write_google_forms_script -- do
// not hand-edit; regenerate from the survey CSV instead.
//
// Usage: script.google.com -> New project -> paste this whole file -> run
// buildSurvey() -> authorize when prompted -> the new Form appears in your
// Drive (its edit + response URLs are also logged to the Apps Script console).

var SURVEY_ITEMS = {json.dumps(items_payload, indent=2)};

var RATING_QUESTION = {json.dumps(RATING_QUESTION)};

function buildSurvey() {{
  var form = FormApp.create({json.dumps(title)});
  form.setDescription(
    'Rate how well each explanation matches the model formula and prediction. ' +
    'Ratings are collected for research evaluation purposes.'
  );
  form.setIsQuiz(false);

  SURVEY_ITEMS.forEach(function(item) {{
    var instanceLines = Object.keys(item.instance_values).map(function(k) {{
      return k + ' = ' + item.instance_values[k];
    }}).join(', ');

    var description =
      'Dataset context: ' + item.domain_context + '\\n\\n' +
      'Model formula (symbolic regression):\\n  ' + item.sr_expression + '\\n\\n' +
      'Global explanation of the formula:\\n  ' + item.sr_explanation + '\\n\\n' +
      'This instance: ' + instanceLines + '\\n' +
      'Model\\'s predicted value: ' + item.predicted_value + '\\n\\n' +
      'Explanation for this specific prediction:\\n  ' + item.local_explanation;

    form.addSectionHeaderItem()
        .setTitle(item.dataset + ' -- item ' + item.item_id)
        .setHelpText(description);

    form.addScaleItem()
        .setTitle(RATING_QUESTION)
        .setBounds(1, 5)
        .setLabels('Not at all', 'Completely')
        .setRequired(true);
  }});

  Logger.log('Edit URL: ' + form.getEditUrl());
  Logger.log('Published URL: ' + form.getPublishedUrl());
}}
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8")
    return path


# ── Phase 3: merge collected ratings back into the Fig nature-3 human_csv ─────

HUMAN_RATING_CSV_FIELDNAMES = ["dataset", "ef_composite", "human_rating"]


def merge_survey_responses(
    items: list[SurveyItem],
    responses_csv_path: str | Path,
    item_id_col: str = "item_id",
    rating_col: str = "rating",
) -> list[dict]:
    """Join collected ratings back onto the exported items by item_id and
    produce the `dataset, ef_composite, human_rating` rows that
    `veritas figures --human-csv` (Fig nature-3) expects.

    responses_csv_path: however your survey platform exports results,
    normalized to at least an `item_id_col` and a `rating_col` -- rename/export
    columns accordingly (both Qualtrics and Google Forms let you relabel
    exported columns, or you can rename them in a spreadsheet before passing
    the file here).
    """
    by_id = {item.item_id: item for item in items}

    with open(responses_csv_path, newline="", encoding="utf-8") as f:
        response_rows = list(csv.DictReader(f))

    out_rows: list[dict] = []
    unmatched: list[str] = []
    for row in response_rows:
        item_id = row.get(item_id_col, "")
        item = by_id.get(item_id)
        if item is None:
            unmatched.append(item_id)
            continue
        try:
            rating = float(row[rating_col])
        except (KeyError, TypeError, ValueError):
            continue
        out_rows.append({
            "dataset": item.dataset,
            "ef_composite": item.ef_composite,
            "human_rating": rating,
        })

    if unmatched:
        shown = unmatched[:5]
        print(
            f"  Warning: {len(unmatched)} response row(s) had an item_id not "
            f"found in the survey items: {shown}"
            + (" …" if len(unmatched) > 5 else "")
        )

    return out_rows


def write_human_ratings_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HUMAN_RATING_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return path