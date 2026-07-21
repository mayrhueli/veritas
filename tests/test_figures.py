"""Smoke tests for paper figures — files render and headline numbers compute."""
import numpy as np
import pytest

from veritas.pipeline.figures import (
    ef_coefficient_of_variation,
    fig_ef_vs_human,
    fig_mf_bar,
    fig_radar_mf_ef,
)

MF = {"california_housing": 0.85, "bike_sharing": 0.78, "energy_efficiency": 0.92,
      "compas": 0.55, "diabetes_linear": 0.81}
EF = {"california_housing": 0.80, "bike_sharing": 0.75, "energy_efficiency": 0.88,
      "compas": 0.70, "diabetes_linear": 0.79}


def test_mf_bar_chart_renders(tmp_path):
    per_seed = {ds: [v - 0.02, v, v + 0.02] for ds, v in MF.items()}
    out = fig_mf_bar(per_seed, tmp_path / "fig2_mf_bar.png")
    assert out.exists() and out.stat().st_size > 0


def test_radar_chart_renders(tmp_path):
    out = fig_radar_mf_ef(MF, EF, tmp_path / "fig5_radar.png")
    assert out.exists() and out.stat().st_size > 0


def test_ef_vs_human_scatter_returns_pearson_r(tmp_path):
    rng = np.random.default_rng(0)
    ef = rng.uniform(0.4, 1.0, 60)
    human = 1 + 4 * ef + rng.normal(0, 0.3, 60)   # strongly correlated
    human = np.clip(human, 1, 5)
    datasets = ["compas", "diabetes_linear", "bike_sharing"] * 20

    out, r = fig_ef_vs_human(list(ef), list(human), datasets,
                             tmp_path / "fig3_ef_vs_h.png")
    assert out.exists()
    # Headline validation criterion from the paper: r > 0.65.
    assert r > 0.65


def test_cv_generalisability_claim():
    cv = ef_coefficient_of_variation(EF)
    # Paper target: CV < 0.2 supports the domain-independence claim.
    assert cv < 0.2

    assert ef_coefficient_of_variation({"a": 0.0, "b": 0.0}) == float("inf")
