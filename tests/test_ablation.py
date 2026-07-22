"""Tests for ablation conditions (paper Table 4) and summary statistics."""
import pytest

from veritas.pipeline.ablation import (
    ABLATION_CSV_FIELDNAMES,
    AblationCondition,
    ExplanationTask,
    run_ablation,
    settings_for,
    summarize_ablation,
)


class TestConditionSettings:
    def test_three_conditions_exist(self):
        assert {c.value for c in AblationCondition} == {
            "full", "no_validator", "single_pass",
        }

    def test_full_uses_validator_and_multi_round(self):
        s = settings_for(AblationCondition.FULL)
        assert s.use_validator and s.max_rounds > 1

    def test_no_validator_removes_only_the_ef_gate(self):
        s = settings_for(AblationCondition.NO_VALIDATOR)
        assert not s.use_validator
        assert s.max_rounds > 1

    def test_single_pass_disables_regeneration(self):
        assert settings_for(AblationCondition.SINGLE_PASS).max_rounds == 1
        assert settings_for(AblationCondition.SINGLE_PASS).use_validator


class TestCSVSchema:
    def test_fieldnames_are_static_and_complete(self):
        for required in ["dataset", "condition", "repeat_idx", "ef_composite",
                         "rounds_used", "converged"]:
            assert required in ABLATION_CSV_FIELDNAMES

    def test_critic_score_not_in_fieldnames(self):
        assert "critic_score" not in ABLATION_CSV_FIELDNAMES


class TestRunAndSummarize:
    def _stub_client(self):
        """Minimal SimpactxClient stub — implements only explain() and compute_ef()."""
        from types import SimpleNamespace
        from veritas.schemas import EFResponse, LocalExplainResponse

        good_ef = EFResponse(
            direction_accuracy=0.9,
            top_k_coverage=1.0,
            rank_correlation=0.8,
            composite=0.9,
            k=2,
            wrong_direction_features=[],
            missing_top_k_features=[],
        )

        class StubClient:
            def explain(self, req):
                ef = good_ef if req.use_validator else None
                return LocalExplainResponse(
                    explanation="bmi increases, age decreases.",
                    ef=ef,
                    rounds_used=1,
                    converged=True,
                    latency_s=0.01,
                )

            def compute_ef(self, req):
                return good_ef

        return StubClient()

    def test_run_ablation_produces_schema_complete_rows(self):
        client = self._stub_client()
        task = ExplanationTask(
            dataset="unit_test", instance_idx=0,
            shap_local={"bmi": 1.0, "age": -0.5},
            feature_names=["bmi", "age"],
            domain_context="ctx",
        )
        rows = run_ablation([task], client, n_repeats=2)
        assert len(rows) == 2 * len(AblationCondition)
        for row in rows:
            assert set(ABLATION_CSV_FIELDNAMES) <= set(row.keys())
            assert 0.0 <= row["ef_composite"] <= 1.0

    def test_summary_reports_delta_vs_full(self):
        client = self._stub_client()
        task = ExplanationTask(
            dataset="unit_test", instance_idx=0,
            shap_local={"bmi": 1.0, "age": -0.5},
            feature_names=["bmi", "age"],
            domain_context="ctx",
        )
        rows = run_ablation([task], client, n_repeats=2)
        summary = summarize_ablation(rows)
        assert "unit_test" in summary
        conditions = summary["unit_test"]
        assert conditions["full"]["delta_ef_vs_full"] == pytest.approx(0.0)
        for stats in conditions.values():
            assert "ef_mean" in stats and "ef_std" in stats
