"""Unit tests for the human-evaluation survey framework (selection, CSV I/O,
exporters, response merging) -- no PySR/Ollama/simpactx required, all pure
functions operating on plain dicts/dataclasses."""
from __future__ import annotations

import csv
import json
import math

import pytest

from tests.conftest import reimport_real_symex_and_veritas_pipeline


def _candidate_row(dataset, sr_fit_idx, instance_idx, ef_composite,
                    sr_converged=True, local_converged=True, error_message=""):
    return {
        "dataset": dataset, "sr_fit_idx": sr_fit_idx, "instance_idx": instance_idx,
        "domain_context": f"{dataset} domain context",
        "sr_expression": "f1 + f2", "sr_r2_test": 0.9, "sr_complexity": 3,
        "sr_explanation": "f1 and f2 increase the output",
        "c_star": 1, "sr_converged": sr_converged,
        "feature_names": json.dumps(["f1", "f2"]),
        "instance_values": json.dumps({"f1": 1.0, "f2": 2.0}),
        "predicted_value": 10.0, "target_value": 9.5,
        "local_explanation": "f1 pushes the prediction up",
        "local_converged": local_converged, "local_rounds_used": 1, "local_latency_s": 0.1,
        "ef_composite": ef_composite, "ef_direction_accuracy": 0.9,
        "ef_top_k_coverage": 0.8, "ef_rank_correlation": 0.5,
        "error_message": error_message,
    }


class TestSelectSurveyItems:
    def test_keeps_only_best_n_per_dataset(self):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import select_survey_items

        rows = [
            _candidate_row("ds_a", 0, 0, ef_composite=0.5),
            _candidate_row("ds_a", 0, 1, ef_composite=0.9),
            _candidate_row("ds_a", 0, 2, ef_composite=0.7),
        ]
        items = select_survey_items(rows, n_per_dataset=2)
        assert [i.instance_idx for i in items] == [1, 2]

    def test_excludes_errors_and_non_convergence(self):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import select_survey_items

        rows = [
            _candidate_row("ds_a", 0, 0, ef_composite=0.9, error_message="boom"),
            _candidate_row("ds_a", 0, 1, ef_composite=0.9, sr_converged=False),
            _candidate_row("ds_a", 0, 2, ef_composite=0.9, local_converged=False),
            _candidate_row("ds_a", 0, 3, ef_composite=0.6),
        ]
        items = select_survey_items(rows, n_per_dataset=5)
        assert len(items) == 1
        assert items[0].instance_idx == 3

    def test_excludes_nan_ef(self):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import select_survey_items

        rows = [_candidate_row("ds_a", 0, 0, ef_composite=float("nan"))]
        assert select_survey_items(rows, n_per_dataset=5) == []

    def test_spans_multiple_datasets_independently(self):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import select_survey_items

        rows = [
            _candidate_row("ds_a", 0, 0, ef_composite=0.9),
            _candidate_row("ds_b", 0, 0, ef_composite=0.8),
        ]
        items = select_survey_items(rows, n_per_dataset=1)
        assert {i.dataset for i in items} == {"ds_a", "ds_b"}

    def test_item_id_is_stable_and_unique(self):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import select_survey_items

        rows = [
            _candidate_row("ds_a", 0, 0, ef_composite=0.9),
            _candidate_row("ds_a", 1, 0, ef_composite=0.8),
        ]
        items = select_survey_items(rows, n_per_dataset=5)
        ids = [i.item_id for i in items]
        assert len(ids) == len(set(ids))


class TestSurveyCsvRoundTrip:
    def test_write_then_read_preserves_fields(self, tmp_path):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import (
            select_survey_items, write_survey_csv, read_survey_csv,
        )

        rows = [_candidate_row("ds_a", 0, 0, ef_composite=0.9)]
        items = select_survey_items(rows, n_per_dataset=5)
        path = write_survey_csv(items, tmp_path / "survey.csv")
        assert path.exists()

        reloaded = read_survey_csv(path)
        assert len(reloaded) == 1
        assert reloaded[0].item_id == items[0].item_id
        assert reloaded[0].dataset == "ds_a"
        assert reloaded[0].instance_values == {"f1": 1.0, "f2": 2.0}
        assert reloaded[0].predicted_value == pytest.approx(10.0)
        assert reloaded[0].ef_composite == pytest.approx(0.9)

    def test_candidates_csv_round_trip(self, tmp_path):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import write_candidates_csv, read_candidates_csv

        rows = [_candidate_row("ds_a", 0, 0, ef_composite=0.9)]
        path = write_candidates_csv(rows, tmp_path / "candidates.csv")
        reloaded = read_candidates_csv(path)
        assert reloaded[0]["sr_converged"] is True
        assert reloaded[0]["ef_composite"] == pytest.approx(0.9)


class TestExporters:
    def _make_items(self):
        from veritas.pipeline.human_survey import select_survey_items
        rows = [
            _candidate_row("diabetes_linear", 0, 0, ef_composite=0.9),
            _candidate_row("friedman1_nonlin", 0, 0, ef_composite=0.8),
        ]
        return select_survey_items(rows, n_per_dataset=5)

    def test_qualtrics_export_contains_expected_markers(self, tmp_path):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import write_qualtrics_advanced_format

        items = self._make_items()
        path = write_qualtrics_advanced_format(items, tmp_path / "qualtrics.txt")
        text = path.read_text(encoding="utf-8")
        assert text.startswith("[[AdvancedFormat]]")
        assert text.count("[[Block:") == len(items)
        assert "[[Question:DB]]" in text
        assert "[[Question:MC:SingleAnswer:Horizontal]]" in text
        assert "[[Choices]]" in text
        assert "f1 + f2" in text  # the formula made it into the block content

    def test_google_forms_script_is_valid_json_payload_and_has_entry_point(self, tmp_path):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import write_google_forms_script

        items = self._make_items()
        path = write_google_forms_script(items, tmp_path / "form.gs")
        text = path.read_text(encoding="utf-8")
        assert "function buildSurvey()" in text
        assert "FormApp.create(" in text
        assert "addScaleItem()" in text

        # The embedded JSON payload must actually be valid JSON.
        start = text.index("var SURVEY_ITEMS = ") + len("var SURVEY_ITEMS = ")
        end = text.index(";\n", start)
        payload = json.loads(text[start:end])
        assert len(payload) == len(items)
        assert payload[0]["dataset"] in {"diabetes_linear", "friedman1_nonlin"}

    def test_text_preview_omits_ef_and_target(self, tmp_path):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import write_survey_text_preview

        items = self._make_items()
        path = write_survey_text_preview(items, tmp_path / "preview.txt")
        text = path.read_text(encoding="utf-8")
        assert "f1 + f2" in text
        assert "f1 pushes the prediction up" in text
        assert "0.9" not in text  # ef_composite must not leak into rater-facing text


class TestMergeSurveyResponses:
    def _write_responses(self, tmp_path, rows):
        path = tmp_path / "responses.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["item_id", "rating"])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_merge_joins_on_item_id(self, tmp_path):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import (
            select_survey_items, merge_survey_responses, write_human_ratings_csv,
            HUMAN_RATING_CSV_FIELDNAMES,
        )

        rows = [_candidate_row("ds_a", 0, 0, ef_composite=0.9)]
        items = select_survey_items(rows, n_per_dataset=5)
        responses_path = self._write_responses(
            tmp_path, [{"item_id": items[0].item_id, "rating": "4"}]
        )

        merged = merge_survey_responses(items, responses_path)
        assert merged == [{"dataset": "ds_a", "ef_composite": pytest.approx(0.9), "human_rating": 4.0}]

        out = write_human_ratings_csv(merged, tmp_path / "human.csv")
        with open(out, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == HUMAN_RATING_CSV_FIELDNAMES
            written = list(reader)
        assert written[0]["human_rating"] == "4.0"

    def test_unmatched_item_id_is_skipped_not_raised(self, tmp_path, capsys):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import select_survey_items, merge_survey_responses

        rows = [_candidate_row("ds_a", 0, 0, ef_composite=0.9)]
        items = select_survey_items(rows, n_per_dataset=5)
        responses_path = self._write_responses(tmp_path, [{"item_id": "nonexistent", "rating": "4"}])

        merged = merge_survey_responses(items, responses_path)
        assert merged == []
        assert "not found" in capsys.readouterr().out

    def test_custom_column_names(self, tmp_path):
        reimport_real_symex_and_veritas_pipeline()
        from veritas.pipeline.human_survey import select_survey_items, merge_survey_responses

        rows = [_candidate_row("ds_a", 0, 0, ef_composite=0.9)]
        items = select_survey_items(rows, n_per_dataset=5)

        path = tmp_path / "responses.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["qid", "score"])
            writer.writeheader()
            writer.writerow({"qid": items[0].item_id, "score": "5"})

        merged = merge_survey_responses(items, path, item_id_col="qid", rating_col="score")
        assert merged == [{"dataset": "ds_a", "ef_composite": pytest.approx(0.9), "human_rating": 5.0}]