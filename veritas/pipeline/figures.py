"""Paper figures — both ECXAI (SR refinement) and SIMPACT-X (full pipeline).

Rendering rules (see CLAUDE.md): plain ASCII tick labels only — no Unicode
subscripts, no LaTeX math.  Legends sit below the plot area via
bbox_to_anchor=(0.5, -0.32), loc="upper center".

ECXAI figures (from benchmark CSV):
  fig_cumulative_pass_rate   — Fig 2 in the ECXAI paper
  fig_c_star_boxplot         — Fig 4
  fig_sr_vs_explanation_complexity — Fig 5 (scatter SR nodes vs c*)
  fig_variance_decomposition — Fig 6 (SR-var vs LLM-var)

SIMPACT-X figures (from evaluation data):
  fig_mf_bar                 — Fig 2 in the Nature paper
  fig_radar_mf_ef            — Fig 5
  fig_ef_vs_human            — Fig 3
  ef_coefficient_of_variation
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr


def fig_mf_bar(
    mf_per_dataset: dict[str, list[float]],
    path: str | Path,
) -> Path:
    """Figure 2: grouped bar of composite MF per dataset, error bars over seeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    datasets = list(mf_per_dataset)
    means = [float(np.mean(mf_per_dataset[d])) for d in datasets]
    stds = [float(np.std(mf_per_dataset[d])) for d in datasets]

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(datasets))
    ax.bar(x, means, yerr=stds, capsize=4, color="steelblue", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylabel("composite MF")
    ax.set_ylim(0, 1)
    ax.set_title("Model fidelity per dataset")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def fig_radar_mf_ef(
    mf: dict[str, float],
    ef: dict[str, float],
    path: str | Path,
) -> Path:
    """Figure 5: radar chart of composite MF and EF across all domains."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    datasets = sorted(set(mf) & set(ef))
    n = len(datasets)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    mf_vals = [mf[d] for d in datasets] + [mf[datasets[0]]]
    ef_vals = [ef[d] for d in datasets] + [ef[datasets[0]]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
    ax.plot(angles, mf_vals, "o-", linewidth=2, label="MF (model fidelity)")
    ax.fill(angles, mf_vals, alpha=0.15)
    ax.plot(angles, ef_vals, "s-", linewidth=2, label="EF (explanation fidelity)")
    ax.fill(angles, ef_vals, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 1)
    ax.set_title("Cross-domain fidelity")
    ax.legend(bbox_to_anchor=(0.5, -0.32), loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_ef_vs_human(
    ef_scores: list[float],
    human_scores: list[float],
    datasets: list[str],
    path: str | Path,
) -> tuple[Path, float]:
    """Figure 3: EF vs human rating scatter with regression line.
    Returns (path, pearson_r) — r(EF, H) is the headline validation number."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ef_arr = np.asarray(ef_scores, dtype=float)
    h_arr = np.asarray(human_scores, dtype=float)
    r, _ = pearsonr(ef_arr, h_arr)

    fig, ax = plt.subplots(figsize=(7, 5))
    unique = sorted(set(datasets))
    cmap = plt.get_cmap("tab10")
    for i, ds in enumerate(unique):
        mask = np.array([d == ds for d in datasets])
        ax.scatter(ef_arr[mask], h_arr[mask], s=30, alpha=0.7,
                   color=cmap(i % 10), label=ds)

    if len(ef_arr) >= 2 and np.std(ef_arr) > 0:
        slope, intercept = np.polyfit(ef_arr, h_arr, 1)
        xs = np.linspace(ef_arr.min(), ef_arr.max(), 50)
        ax.plot(xs, slope * xs + intercept, "k--", linewidth=1.5)

    ax.set_xlabel("EF (explanation fidelity)")
    ax.set_ylabel("human rating H (1-5)")
    ax.set_title(f"EF vs human rating  (Pearson r = {r:.3f})")
    ax.grid(alpha=0.3)
    ax.legend(bbox_to_anchor=(0.5, -0.32), loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path, float(r)


def ef_coefficient_of_variation(ef_per_dataset: dict[str, float]) -> float:
    """CV of EF across datasets — the single-number generalisability claim
    (paper target: CV < 0.2)."""
    values = np.array(list(ef_per_dataset.values()), dtype=float)
    mean = values.mean()
    if mean == 0:
        return float("inf")
    return float(values.std() / mean)


# ── ECXAI figures ──────────────────────────────────────────────────────────────

_LEVELS = ["c0\ntrend", "c1\ndir.", "c2\nmag.", "c3\ninter.", "c4\nfull"]
_LEVEL_KEYS = ["delta_c0", "delta_c1", "delta_c2", "delta_c3", "delta_c4"]


def fig_cumulative_pass_rate(
    rows: list[dict],
    path: str | Path,
    tau: float | None = None,
) -> Path:
    """ECXAI Fig 2: cumulative pass rate per dataset x complexity level.

    A run "passes at level c" when it converged with c_star == c.
    The cumulative curve shows the fraction that has passed at or before c.

    rows: benchmark CSV rows (from evaluation.read_csv or benchmark.run_benchmark).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    from collections import defaultdict
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("tab10")

    for i, (dataset, ds_rows) in enumerate(sorted(by_dataset.items())):
        n_total = len(ds_rows)
        cumulative = []
        for level_idx in range(5):
            passed = sum(
                1 for r in ds_rows
                if r.get("converged") and int(r.get("c_star", -1)) == level_idx
            )
            cumulative.append(passed)
        cum_pct = np.cumsum(cumulative) / n_total * 100

        xs = list(range(5))
        color = cmap(i % 10)
        ax.step(xs, cum_pct, where="post", linewidth=2,
                color=color, label=dataset, marker="o", markersize=5)

    ax.set_xticks(range(5))
    ax.set_xticklabels(["c0\ntrend", "c1\ndir.", "c2\nmag.", "c3\ninter.", "c4\nfull"])
    ax.set_ylabel("Cumulative pass rate (%)")
    ax.set_xlabel("Explanation complexity level c*")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.set_title("Cumulative pass rate per complexity level")
    ax.legend(bbox_to_anchor=(0.5, -0.32), loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_c_star_boxplot(rows: list[dict], path: str | Path) -> Path:
    """ECXAI Fig 4: boxplot + strip of c* per dataset (converged runs only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    from collections import defaultdict
    by_dataset: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        if row.get("converged") and int(row.get("c_star", -1)) >= 0:
            by_dataset[row["dataset"]].append(int(row["c_star"]))

    datasets = sorted(by_dataset)
    data = [by_dataset[d] for d in datasets]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "linewidth": 2})
    cmap = plt.get_cmap("tab10")
    for i, (patch, vals) in enumerate(zip(bp["boxes"], data)):
        patch.set_facecolor(cmap(i % 10))
        patch.set_alpha(0.6)
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(vals))
        ax.scatter([i + 1 + j for j in jitter], vals, s=15, alpha=0.7,
                   color=cmap(i % 10), zorder=3)

    ax.set_xticks(range(1, len(datasets) + 1))
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_yticks(range(5))
    ax.set_yticklabels(["c0\ntrend", "c1\ndir.", "c2\nmag.", "c3\ninter.", "c4\nfull"])
    ax.set_ylabel("Min. explanation complexity c*")
    ax.set_title("Distribution of minimum explanation complexity needed")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_sr_vs_explanation_complexity(rows: list[dict], path: str | Path) -> tuple[Path, float]:
    """ECXAI Fig 5: scatter of SR node count vs c* (converged runs only).
    Returns (path, pearson_r) — paper reports r=0.28."""
    from scipy.stats import pearsonr
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    xs, ys, labels = [], [], []
    for row in rows:
        if row.get("converged") and int(row.get("c_star", -1)) >= 0:
            complexity = row.get("sr_complexity")
            c_star = row.get("c_star")
            if complexity is not None and c_star is not None:
                try:
                    xs.append(float(complexity))
                    ys.append(float(c_star))
                    labels.append(row["dataset"])
                except (TypeError, ValueError):
                    pass

    if len(xs) < 2:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Not enough data", ha="center", va="center")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return path, float("nan")

    xs_arr = np.array(xs)
    ys_arr = np.array(ys)
    r, _ = pearsonr(xs_arr, ys_arr)

    fig, ax = plt.subplots(figsize=(7, 5))
    unique = sorted(set(labels))
    cmap = plt.get_cmap("tab10")
    for i, ds in enumerate(unique):
        mask = np.array([l == ds for l in labels])
        ax.scatter(xs_arr[mask], ys_arr[mask] + np.random.default_rng(i).uniform(-0.1, 0.1, mask.sum()),
                   s=20, alpha=0.6, color=cmap(i % 10), label=ds)

    slope, intercept = np.polyfit(xs_arr, ys_arr, 1)
    xline = np.linspace(xs_arr.min(), xs_arr.max(), 50)
    ax.plot(xline, slope * xline + intercept, "k--", linewidth=1.5,
            label=f"slope = +{slope:.2f}")

    ax.set_xlabel("SR expression complexity (node count)")
    ax.set_yticks(range(5))
    ax.set_yticklabels(["c0 trend", "c1 dir.", "c2 mag.", "c3 inter.", "c4 full"])
    ax.set_ylabel("Min. explanation complexity c*")
    ax.set_title(f"SR complexity vs explanation complexity  (r = {r:.2f})")
    ax.legend(bbox_to_anchor=(0.5, -0.32), loc="upper center", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path, float(r)


def fig_variance_decomposition(
    variance_dict: dict[str, dict],
    path: str | Path,
) -> Path:
    """ECXAI Fig 6: grouped bar of SR-variance vs LLM-variance per dataset.

    variance_dict: output of evaluation.variance_decomposition().
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    datasets = sorted(variance_dict)
    sr_vars = [variance_dict[d].get("sr_var", 0.0) for d in datasets]
    llm_vars = [variance_dict[d].get("llm_var", 0.0) for d in datasets]

    x = np.arange(len(datasets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, sr_vars, width, label="SR variance (different PySR fits)",
           color="steelblue", edgecolor="black")
    ax.bar(x + width / 2, llm_vars, width, label="LLM variance (same expression)",
           color="darkorange", edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylabel("Std of c*")
    ax.set_title("SR variance vs LLM variance in explanation complexity")
    ax.legend(bbox_to_anchor=(0.5, -0.36), loc="upper center", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path
