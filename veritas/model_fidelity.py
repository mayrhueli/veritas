"""Model Fidelity (MF): does the model reflect relationships present in the data?

rho_pdp       mean Spearman correlation between each feature's partial
              dependence curve and the binned mean of the target in the data
monotonicity  mean monotonicity of the partial dependence curves, in [0, 1]
rho_rank      Spearman correlation between global SHAP importance and
              permutation importance; a low value means the two disagree
              about what the model relies on

composite = ((rho_pdp + 1) / 2 + monotonicity + (rho_rank + 1) / 2) / 3
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import r2_score


@dataclass
class MFResult:
    rho_pdp: float
    monotonicity: float
    rho_rank: float
    composite: float
    per_feature_pdp_corr: dict[str, float] = field(default_factory=dict)
    per_feature_monotonicity: dict[str, float] = field(default_factory=dict)
    permutation_importance: dict[str, float] = field(default_factory=dict)


def pdp_curve(
    predict_fn,
    X: np.ndarray,
    feature_idx: int,
    grid_size: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Partial dependence of predict_fn on one feature over a quantile grid."""
    values = X[:, feature_idx]
    quantiles = np.linspace(0.05, 0.95, grid_size)
    grid = np.unique(np.quantile(values, quantiles))

    pdp = np.empty(len(grid))
    Xc = X.copy()
    for g, v in enumerate(grid):
        Xc[:, feature_idx] = v
        pdp[g] = float(np.mean(predict_fn(Xc)))
    return grid, pdp


def _binned_marginal(
    X: np.ndarray, y: np.ndarray, feature_idx: int, grid: np.ndarray
) -> np.ndarray:
    """Empirical mean of y per grid bin (nearest grid point assignment)."""
    assignment = np.argmin(
        np.abs(X[:, feature_idx][:, None] - grid[None, :]), axis=1
    )
    means = np.full(len(grid), np.nan)
    for g in range(len(grid)):
        mask = assignment == g
        if mask.any():
            means[g] = float(y[mask].mean())
    return means


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho, _ = spearmanr(a, b)
    return 0.0 if np.isnan(rho) else float(rho)


def pdp_monotonicity(pdp_values: np.ndarray) -> float:
    """|sum of step signs| / number of non-zero steps.  1.0 for flat curves
    (an inactive feature is trivially monotone)."""
    diffs = np.diff(pdp_values)
    nonzero = diffs[diffs != 0]
    if len(nonzero) == 0:
        return 1.0
    return float(abs(np.sum(np.sign(nonzero))) / len(nonzero))


def permutation_importances(
    predict_fn,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Mean R2 drop when each feature column is shuffled."""
    rng = np.random.default_rng(seed)
    baseline = r2_score(y, predict_fn(X))

    importances: dict[str, float] = {}
    for j, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            drops.append(baseline - r2_score(y, predict_fn(Xp)))
        importances[name] = float(np.mean(drops))
    return importances


def importance_rank_correlation(
    importance_a: dict[str, float],
    importance_b: dict[str, float],
) -> float:
    """Spearman rank correlation over the common feature set."""
    common = sorted(set(importance_a) & set(importance_b))
    if len(common) < 3:
        return 0.0
    a = np.array([importance_a[f] for f in common])
    b = np.array([importance_b[f] for f in common])
    return _safe_spearman(a, b)


def compute_model_fidelity(
    predict_fn,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    shap_global: dict[str, float],
    grid_size: int = 20,
    n_repeats: int = 5,
    seed: int = 0,
) -> MFResult:
    """Compute all MF sub-scores and the composite.

    shap_global: global SHAP importances (mean |SHAP| per feature), used for
    rho_rank against permutation importance.
    """
    per_pdp_corr: dict[str, float] = {}
    per_mono: dict[str, float] = {}

    for j, name in enumerate(feature_names):
        grid, pdp = pdp_curve(predict_fn, X, j, grid_size=grid_size)
        marginal = _binned_marginal(X, y, j, grid)
        valid = ~np.isnan(marginal)
        per_pdp_corr[name] = _safe_spearman(pdp[valid], marginal[valid])
        per_mono[name] = pdp_monotonicity(pdp)

    rho_pdp = float(np.mean(list(per_pdp_corr.values()))) if per_pdp_corr else 0.0
    monotonicity = float(np.mean(list(per_mono.values()))) if per_mono else 0.0

    perm = permutation_importances(
        predict_fn, X, y, feature_names, n_repeats=n_repeats, seed=seed
    )
    rho_rank = importance_rank_correlation(shap_global, perm)

    composite = ((rho_pdp + 1) / 2 + monotonicity + (rho_rank + 1) / 2) / 3

    return MFResult(
        rho_pdp=rho_pdp,
        monotonicity=monotonicity,
        rho_rank=rho_rank,
        composite=float(composite),
        per_feature_pdp_corr=per_pdp_corr,
        per_feature_monotonicity=per_mono,
        permutation_importance=perm,
    )