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
    def test_all_five_paper_conditions_exist(self):
        assert {c.value for c in AblationCondition} == {
            "full", "no_critic", "no_validator", "single_pass", "single_llm",
        }

    def test_full_uses_everything(self):
        s = settings_for(AblationCondition.FULL)
        assert s.use_critic and s.use_validator and s.max_rounds > 1
        assert not s.single_llm

    def test_no_critic_removes_only_the_critic(self):
        s = settings_for(AblationCondition.NO_CRITIC)
        assert not s.use_critic
        assert s.use_validator and s.max_rounds > 1

    def test_no_validator_removes_only_the_ef_gate(self):
        s = settings_for(AblationCondition.NO_VALIDATOR)
        assert not s.use_validator
        assert s.use_critic

    def test_single_pass_disables_regeneration(self):
        assert settings_for(AblationCondition.SINGLE_PASS).max_rounds == 1

    def test_single_llm_keeps_all_components_but_one_model(self):
        s = settings_for(AblationCondition.SINGLE_LLM)
        assert s.single_llm
        assert s.use_critic and s.use_validator


class TestCSVSchema:
    def test_fieldnames_are_static_and_complete(self):
        # Static fieldnames per CLAUDE.md — never rows[0].keys().
        for required in ["dataset", "condition", "repeat_idx", "ef_composite",
                         "critic_score", "rounds_used", "converged"]:
            assert required in ABLATION_CSV_FIELDNAMES


class TestRunAndSummarize:
    def _stub_clients(self):
        from types import SimpleNamespace

        good_text = ("Higher bmi increases the prediction, while higher age "
                     "decreases it.")
        good_critic = '{"score": 0.9, "issues": [], "suggestion": null}'

        class Stub:
            def __init__(self, text):
                self.text = text

            def generate(self, prompt):
                return SimpleNamespace(text=self.text)

        return Stub(good_text), Stub(good_critic)

    def test_run_ablation_produces_schema_complete_rows(self):
        explainer, critic = self._stub_clients()
        task = ExplanationTask(
            dataset="unit_test", instance_idx=0,
            shap_local={"bmi": 1.0, "age": -0.5},
            feature_names=["bmi", "age"],
            domain_context="ctx",
        )
        rows = run_ablation([task], explainer, critic, n_repeats=2)
        assert len(rows) == 2 * len(AblationCondition)
        for row in rows:
            assert set(ABLATION_CSV_FIELDNAMES) <= set(row.keys())
            # EF must be reported even under no_validator (post-hoc).
            assert 0.0 <= row["ef_composite"] <= 1.0

    def test_summary_reports_delta_vs_full(self):
        explainer, critic = self._stub_clients()
        task = ExplanationTask(
            dataset="unit_test", instance_idx=0,
            shap_local={"bmi": 1.0, "age": -0.5},
            feature_names=["bmi", "age"],
            domain_context="ctx",
        )
        rows = run_ablation([task], explainer, critic, n_repeats=2)
        summary = summarize_ablation(rows)
        assert "unit_test" in summary
        conditions = summary["unit_test"]
        assert conditions["full"]["delta_ef_vs_full"] == pytest.approx(0.0)
        for stats in conditions.values():
            assert "ef_mean" in stats and "ef_std" in stats
