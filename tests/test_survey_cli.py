"""End-to-end test for `veritas survey` / `veritas survey-merge`: one CLI call
should produce the candidates CSV, the selected-items survey CSV, the text
preview, the Qualtrics file, and the Google Forms script; a second CLI call
should merge a fake set of collected ratings back into a human_csv usable by
`veritas figures --human-csv`.

Real load_dataset/load_groups/grouped_train_test_split run unstubbed (a tiny
synthetic farrowing-shaped CSV, mirroring test_ablation_cli.py). fit_sr,
refinement_loop, compute_shap, find_prototypes, and regeneration_loop are
replaced with fast, deterministic stand-ins -- no PySR/Julia or live LLM
service required to run this test (human_survey.py uses direct local imports,
not the simpactx-api HTTP client, so there is no client to stub here).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field

import numpy as np
import pytest

from tests.conftest import reimport_real_symex_and_veritas_pipeline


def _write_dataset_specs_yaml(tmp_path, csv_path):
    specs_path = tmp_path / "dataset_specs.yaml"
    specs_path.write_text(f"""
datasets:
  - name: farrowing
    description: test fixture
    source: csv
    csv_path: {csv_path}
    group_column: id
    domain_context: test domain context
    pysr_binary_ops: ["+", "-", "*"]
    pysr_unary_ops: ["square", "abs"]
    pysr_parsimony: 0.03
    pysr_maxsize: 20
    populations: 20
    target_column: target
""")
    return specs_path


def _write_farrowing_shaped_csv(tmp_path):
    csv_path = tmp_path / "farrowing_like.csv"
    lines = ["id,f1,f2,always_nan,target"]
    for sow in range(12):
        for t in range(4):
            lines.append(f"sow{sow},{0.1 * (sow + t)},{0.05 * t},,{10.0 - t}")
    csv_path.write_text("\n".join(lines) + "\n")
    return csv_path


@dataclass
class _FakeSR:
    expression_str: str = "f1 + f2"
    r2_train: float = 0.9
    r2_test: float = 0.85
    complexity: int = 3
    sympy_expr: object = None
    feature_names: list = field(default_factory=lambda: ["f1", "f2"])


@dataclass
class _FakeRefinement:
    explanation: str = "f1 and f2 increase the output"
    c_star: int = 1
    converged: bool = True
    latency_s: float = 0.1
    delta_c0: float = 0.01
    delta_c1: float = 0.01
    delta_c2: float = 0.01
    delta_c3: float = 0.01
    delta_c4: float = 0.01


class _FakeSHAPResult:
    def __init__(self):
        self.local_values = {"f1": 0.3, "f2": 0.1}
        self.global_importance = {"f1": 0.3, "f2": 0.1}


class _FakeEF:
    def __init__(self, composite=0.85):
        self.direction_accuracy = 0.9
        self.top_k_coverage = 0.8
        self.rank_correlation = 0.5
        self.composite = composite


class _FakeRegenerationResult:
    def __init__(self):
        self.explanation = "f1 pushes the prediction up"
        self.ef = _FakeEF()
        self.rounds_used = 1
        self.converged = True
        self.latency_s = 0.05


class _FakeClients:
    explainer = None
    validator = None
    local = None


def _install_stubs(monkeypatch):
    import veritas.pipeline.human_survey as hs

    monkeypatch.setattr(hs, "fit_sr", lambda **kw: _FakeSR())
    monkeypatch.setattr(hs, "adaptive_tau", lambda y_train: 0.01)
    monkeypatch.setattr(
        hs, "sample_uniform_validation_grid",
        lambda X_train, n=200: X_train[:min(n, len(X_train))],
    )
    monkeypatch.setattr(hs, "refinement_loop", lambda **kw: _FakeRefinement())
    monkeypatch.setattr(hs, "evaluate_expr", lambda expr, X, names: np.asarray(X)[:, 0])
    monkeypatch.setattr(hs, "compute_shap", lambda **kw: _FakeSHAPResult())
    monkeypatch.setattr(hs, "find_prototypes", lambda **kw: [])
    monkeypatch.setattr(hs, "regeneration_loop", lambda **kw: _FakeRegenerationResult())


class TestSurveyCLI:
    def test_survey_then_merge_produces_all_artifacts(self, tmp_path, monkeypatch):
        reimport_real_symex_and_veritas_pipeline()
        import veritas.interfaces.cli.run as cli_run

        _install_stubs(monkeypatch)
        monkeypatch.setattr(cli_run, "_build_clients", lambda: _FakeClients())

        data_csv = _write_farrowing_shaped_csv(tmp_path)
        specs_yaml = _write_dataset_specs_yaml(tmp_path, data_csv)

        candidates_csv = tmp_path / "candidates.csv"
        survey_csv = tmp_path / "survey.csv"
        preview = tmp_path / "preview.txt"
        qualtrics = tmp_path / "qualtrics.txt"
        gform = tmp_path / "form.gs"

        survey_args = argparse.Namespace(
            dataset="farrowing", config=specs_yaml,
            sr_fits=1, n_instances=5, n_per_dataset=3, iterations=1, backend="pysr",
            candidates_csv=str(candidates_csv), survey_csv=str(survey_csv),
            preview=str(preview), qualtrics=str(qualtrics), gform_script=str(gform),
        )
        rc = cli_run.cmd_survey(survey_args)
        assert rc == 0, "a fully successful run should exit 0"

        # Candidates CSV: real rows, no errors in this stubbed run.
        assert candidates_csv.exists()
        with open(candidates_csv, newline="", encoding="utf-8") as f:
            cand_rows = list(csv.DictReader(f))
        assert len(cand_rows) == 5
        assert all(r["error_message"] == "" for r in cand_rows)
        assert all(r["sr_expression"] == "f1 + f2" for r in cand_rows)

        # Survey CSV: selected items, capped at n_per_dataset.
        assert survey_csv.exists()
        with open(survey_csv, newline="", encoding="utf-8") as f:
            survey_rows = list(csv.DictReader(f))
        assert len(survey_rows) == 3
        assert all(r["dataset"] == "farrowing" for r in survey_rows)
        assert all(r["local_explanation"] == "f1 pushes the prediction up" for r in survey_rows)

        # Preview / Qualtrics / Google Forms script all written and non-empty.
        assert preview.exists() and preview.stat().st_size > 0
        assert qualtrics.exists() and "[[AdvancedFormat]]" in qualtrics.read_text(encoding="utf-8")
        assert gform.exists() and "function buildSurvey()" in gform.read_text(encoding="utf-8")

        # ── Now merge fake collected ratings back into a human_csv ──────────
        item_ids = [r["item_id"] for r in survey_rows]
        responses_csv = tmp_path / "responses.csv"
        with open(responses_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["item_id", "rating"])
            writer.writeheader()
            for i, item_id in enumerate(item_ids):
                writer.writerow({"item_id": item_id, "rating": str(3 + i)})

        human_csv = tmp_path / "human.csv"
        merge_args = argparse.Namespace(
            items_csv=str(survey_csv), responses_csv=str(responses_csv),
            item_id_col="item_id", rating_col="rating", out=str(human_csv),
        )
        rc = cli_run.cmd_survey_merge(merge_args)
        assert rc == 0

        assert human_csv.exists()
        with open(human_csv, newline="", encoding="utf-8") as f:
            human_rows = list(csv.DictReader(f))
        assert len(human_rows) == len(item_ids)
        assert set(human_rows[0].keys()) == {"dataset", "ef_composite", "human_rating"}
        assert all(r["dataset"] == "farrowing" for r in human_rows)

    def test_no_well_performing_items_fails_clearly(self, tmp_path, monkeypatch, capsys):
        reimport_real_symex_and_veritas_pipeline()
        import veritas.interfaces.cli.run as cli_run
        import veritas.pipeline.human_survey as hs

        _install_stubs(monkeypatch)
        # Force every instance to look unconverged so selection finds nothing.
        monkeypatch.setattr(hs, "regeneration_loop", lambda **kw: type(
            "R", (), {"explanation": "x", "ef": None, "rounds_used": 1,
                      "converged": False, "latency_s": 0.01},
        )())
        monkeypatch.setattr(cli_run, "_build_clients", lambda: _FakeClients())

        data_csv = _write_farrowing_shaped_csv(tmp_path)
        specs_yaml = _write_dataset_specs_yaml(tmp_path, data_csv)

        args = argparse.Namespace(
            dataset="farrowing", config=specs_yaml,
            sr_fits=1, n_instances=3, n_per_dataset=3, iterations=1, backend="pysr",
            candidates_csv=str(tmp_path / "candidates.csv"),
            survey_csv=str(tmp_path / "survey.csv"),
            preview=str(tmp_path / "preview.txt"),
            qualtrics=str(tmp_path / "qualtrics.txt"),
            gform_script=str(tmp_path / "form.gs"),
        )
        rc = cli_run.cmd_survey(args)
        assert rc == 1
        assert "No well-performing instances" in capsys.readouterr().err