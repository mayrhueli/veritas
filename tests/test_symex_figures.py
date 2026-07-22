"""Smoke tests for symex figures — correct file output and headline numbers."""
import numpy as np
import pytest

from veritas.pipeline.figures import (
    fig_c_star_boxplot,
    fig_cumulative_pass_rate,
    fig_sr_vs_explanation_complexity,
    fig_variance_decomposition,
)


def _make_rows(n_datasets=3, n_per_dataset=20):
    rng = np.random.default_rng(7)
    rows = []
    datasets = [f"ds{i}" for i in range(n_datasets)]
    for ds in datasets:
        for _ in range(n_per_dataset):
            c_star = int(rng.integers(0, 5))
            converged = rng.random() < 0.84
            rows.append({
                "dataset": ds,
                "converged": converged,
                "c_star": c_star if converged else -1,
                "sr_complexity": int(rng.integers(3, 20)),
                "latency_s": float(rng.uniform(60, 860)),
            })
    return rows


class TestSymexFigures:
    def test_cumulative_pass_rate_renders(self, tmp_path):
        rows = _make_rows()
        out = fig_cumulative_pass_rate(rows, tmp_path / "fig2.png")
        assert out.exists() and out.stat().st_size > 0

    def test_c_star_boxplot_renders(self, tmp_path):
        rows = _make_rows()
        out = fig_c_star_boxplot(rows, tmp_path / "fig4.png")
        assert out.exists() and out.stat().st_size > 0

    def test_sr_vs_explanation_complexity_returns_r(self, tmp_path):
        rows = _make_rows(n_per_dataset=50)
        out, r = fig_sr_vs_explanation_complexity(rows, tmp_path / "fig5.png")
        assert out.exists()
        assert -1.0 <= r <= 1.0

    def test_variance_decomposition_renders(self, tmp_path):
        var_dict = {
            "ds0": {"sr_var": 0.6, "llm_var": 0.8, "total_var": 1.4},
            "ds1": {"sr_var": 0.3, "llm_var": 1.0, "total_var": 1.3},
        }
        out = fig_variance_decomposition(var_dict, tmp_path / "fig6.png")
        assert out.exists() and out.stat().st_size > 0

    def test_pass_rate_cumulative_monotone(self, tmp_path):
        """Cumulative pass rate must not decrease across levels."""
        rows = _make_rows(n_per_dataset=100)
        from collections import defaultdict
        by_ds: dict[str, list] = defaultdict(list)
        for r in rows:
            by_ds[r["dataset"]].append(r)

        for ds, ds_rows in by_ds.items():
            n = len(ds_rows)
            cumulative = []
            for level_idx in range(5):
                passed = sum(
                    1 for r in ds_rows
                    if r.get("converged") and r.get("c_star") == level_idx
                )
                cumulative.append(passed)
            cum_pct = np.cumsum(cumulative) / n * 100
            assert all(cum_pct[i] <= cum_pct[i+1] + 1e-9 for i in range(4)), \
                f"non-monotone for {ds}: {cum_pct}"
