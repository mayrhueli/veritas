import numpy as np
import pytest

from veritas.model_fidelity import (
    compute_model_fidelity,
    importance_rank_correlation,
    pdp_curve,
    pdp_monotonicity,
    permutation_importances,
)

FEATURES = ["a", "b", "c", "d"]
X = np.random.default_rng(42).uniform(-1, 1, (500, 4))
Y = 3 * X[:, 0] + 2 * X[:, 1] - X[:, 2]


def predict(X):
    return 3 * X[:, 0] + 2 * X[:, 1] - X[:, 2]


def test_pdp_of_a_linear_feature_is_monotone():
    _, pdp = pdp_curve(predict, X, feature_idx=0)
    assert pdp_monotonicity(pdp) == 1.0


def test_pdp_of_an_unused_feature_is_flat_and_counts_as_monotone():
    _, pdp = pdp_curve(predict, X, feature_idx=3)
    assert np.allclose(pdp, pdp[0])
    assert pdp_monotonicity(pdp) == 1.0


def test_pdp_of_a_sine_is_not_monotone():
    X = np.random.default_rng(0).uniform(0, 4 * np.pi, (500, 1))
    _, pdp = pdp_curve(lambda X: np.sin(X[:, 0]), X, feature_idx=0)
    assert pdp_monotonicity(pdp) < 0.7


def test_permutation_importance_follows_the_coefficients():
    importance = permutation_importances(predict, X, Y, FEATURES, seed=0)
    assert importance["a"] > importance["b"] > importance["c"] > importance["d"]
    assert importance["d"] == pytest.approx(0.0, abs=1e-9)


def test_rank_correlation():
    a = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert importance_rank_correlation(a, dict(a)) == pytest.approx(1.0)
    assert importance_rank_correlation(a, {"a": 1.0, "b": 2.0, "c": 3.0}) == pytest.approx(-1.0)
    assert importance_rank_correlation({"a": 1.0}, {"a": 1.0}) == 0.0


def test_faithful_model_scores_high():
    mf = compute_model_fidelity(predict, X, Y, FEATURES, {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0})
    assert mf.monotonicity == 1.0
    assert mf.rho_rank == pytest.approx(1.0)
    assert mf.composite > 0.85
    assert mf.composite == pytest.approx(
        ((mf.rho_pdp + 1) / 2 + mf.monotonicity + (mf.rho_rank + 1) / 2) / 3
    )


def test_shap_that_contradicts_the_model_lowers_rho_rank():
    mf = compute_model_fidelity(predict, X, Y, FEATURES, {"a": 0.1, "b": 0.5, "c": 2.0, "d": 3.0})
    assert mf.rho_rank == pytest.approx(-1.0)


def test_same_seed_gives_the_same_result():
    shap_global = dict.fromkeys(FEATURES, 1.0)
    first = compute_model_fidelity(predict, X, Y, FEATURES, shap_global)
    assert first == compute_model_fidelity(predict, X, Y, FEATURES, shap_global)