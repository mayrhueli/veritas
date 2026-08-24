"""Paper figures — both symex (SR refinement) and SIMPACT-X (full pipeline).

Rendering rules (see CLAUDE.md): plain ASCII tick labels only — no Unicode
subscripts, no LaTeX math.  Legends sit below the plot area via
bbox_to_anchor=(0.5, -0.32), loc="upper center".

symex figures (from benchmark CSV):
  fig_cumulative_pass_rate   — Fig 2 in the symex paper
  fig_c_star_boxplot         — Fig 4
  fig_sr_vs_explanation_complexity — Fig 5 (scatter SR nodes vs c*)
  fig_variance_decomposition — Fig 6 (SR-var vs LLM-var)

SIMPACT-X figures (from evaluation data):
  fig_mf_bar                 — Fig 2 in the Nature paper
  fig_radar_mf_ef            — Fig 5
  fig_ef_vs_human            — Fig 3
  ef_coefficient_of_variation

Farrowing complexity sweep (from the sweep CSV, see complexity_sweep.py):
  fig_accuracy_vs_verifiability — MAE vs convergence rate across maxsize

Ablation study (from the ablation CSV, see ablation.py — paper Table 4):
  fig_ablation_ef_by_condition — EF per condition (FULL/NO_VALIDATOR/SINGLE_PASS/NO_BRIDGE)
  fig_bridge_effect            — paired FULL vs NO_BRIDGE EF per instance
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr


# -----------------------------------------------------------------------------
# Global plotting style
# -----------------------------------------------------------------------------

plt.style.use("seaborn-v0_8-whitegrid")

matplotlib.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.titleweight": "bold",

    "xtick.labelsize": 10,
    "ytick.labelsize": 10,

    "legend.fontsize": 10,

    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.facecolor": "white",
    "figure.facecolor": "white",

    "grid.alpha": 0.4,
    "grid.color": "#D1D5DB",
    "grid.linestyle": "-",

    "savefig.bbox": "tight",
})


PRIMARY = "#003a7d"
SECONDARY = "#ff66cc"
ACCENT = "#ff9933"

PALETTE = [
    "#003a7d",
    "#ff66cc",
    "#ff9933",
    "#008dff",
    "#4ecb8d",
    "#c701ff",
    "#f9e858",
    "#d83034",
    "#c8c8c8",
]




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
    #ax.bar(x, means, yerr=stds, capsize=4, color="steelblue", edgecolor="black")

    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        color=PRIMARY,
        edgecolor="none",
        alpha=0.9,
    )
    
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylabel("composite MF")
    ax.set_ylim(0, 1)
    #ax.set_title("Model fidelity per dataset")
    ax.set_title("Model Fidelity per Dataset", pad=15)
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
    ax.plot(
        angles,
        mf_vals,
        color=PRIMARY,
        linewidth=2.5,
        marker="o",
        markersize=6,
        label="MF (model fidelity)",
    )

    ax.fill(
        angles,
        mf_vals,
        color=PRIMARY,
        alpha=0.12,
    )

    ax.plot(
        angles,
        ef_vals,
        color=SECONDARY,
        linewidth=2.5,
        marker="o",
        markersize=6,
        label="EF (explanation fidelity)",
    )

    ax.fill(
        angles,
        ef_vals,
        color=SECONDARY,
        alpha=0.12,
    )
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(datasets)
    ax.tick_params(axis="x", pad=12)
    for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
        if np.cos(angle) >= 0:
            label.set_ha("left")
        else:
            label.set_ha("right")

    ax.set_ylim(0, 1)
    #ax.set_title("Cross-domain fidelity")
    ax.set_title("Cross-domain Fidelity", pad=25)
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
    colors = PALETTE
    for i, ds in enumerate(unique):
        mask = np.array([d == ds for d in datasets])
        
        ax.scatter(ef_arr[mask], h_arr[mask], s=60, alpha=0.75,edgecolors="white",linewidths=0.6,
                   color=colors[i % len(colors)], label=ds)

    if len(ef_arr) >= 2 and np.std(ef_arr) > 0:
        slope, intercept = np.polyfit(ef_arr, h_arr, 1)
        xs = np.linspace(ef_arr.min(), ef_arr.max(), 50)
        ax.plot(xs, slope * xs + intercept, color="#111827", linestyle="--", linewidth=2)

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


# ── symex figures ──────────────────────────────────────────────────────────────


def fig_cumulative_pass_rate(
    rows: list[dict],
    path: str | Path,
    tau: float | None = None,
) -> Path:
    """symex Fig 2: cumulative pass rate per dataset x complexity level.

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
    colors = PALETTE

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
        color = colors[i % len(colors)]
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
    """symex Fig 4: boxplot + strip of c* per dataset (converged runs only)."""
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
    #bp = ax.boxplot(data, patch_artist=True, showfliers=False,
    #                medianprops={"color": "black", "linewidth": 2})
    bp = ax.boxplot(
        data,
        patch_artist=True,
        showfliers=False,
        widths=0.6,
        medianprops={
            "color": "#111827",
            "linewidth": 2.2,
        },
        whiskerprops={
            "color": "#6B7280",
            "linewidth": 1.2,
        },
        capprops={
            "color": "#6B7280",
            "linewidth": 1.2,
        },
    )
    colors = PALETTE
    for i, (patch, vals) in enumerate(zip(bp["boxes"], data)):
        #patch.set_facecolor(colors[i % len(colors)])
        #patch.set_alpha(0.6)
        patch.set_facecolor(PALETTE[i % len(PALETTE)])
        patch.set_alpha(0.75)
        patch.set_edgecolor("none")
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, len(vals))
        ax.scatter([i + 1 + j for j in jitter], vals,s=60, alpha=0.75,edgecolors="white",linewidths=0.6,
                   color=colors[i % len(colors)], zorder=3)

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

#### variante 2

def fig_c_star_boxplot(rows: list[dict], path: str | Path) -> Path:
    from pathlib import Path
    from collections import defaultdict

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for row in rows:
        if row.get("converged") and int(row.get("c_star", -1)) >= 0:
            records.append(
                {
                    "dataset": row["dataset"],
                    "c_star": int(row["c_star"]),
                }
            )

    df = pd.DataFrame(records)

    sns.set_theme(style="whitegrid", context="talk")

    fig, ax = plt.subplots(figsize=(9, 5))

    # Violin
    sns.violinplot(
        data=df,
        x="dataset",
        y="c_star",
        palette=PALETTE,
        inner=None,
        cut=0,
        linewidth=0,
        ax=ax,
    )

    # Boxplot darüber
    sns.boxplot(
        data=df,
        x="dataset",
        y="c_star",
        width=0.25,
        showcaps=True,
        showfliers=False,
        boxprops={"facecolor": "white", "zorder": 3},
        whiskerprops={"linewidth": 1.5},
        medianprops={"color": "#111827", "linewidth": 2},
        ax=ax,
    )

    # Punkte
    sns.stripplot(
        data=df,
        x="dataset",
        y="c_star",
        palette=PALETTE,
        size=7,
        jitter=0.16,
        alpha=0.7,
        edgecolor="white",
        linewidth=0.5,
        ax=ax,
    )

    ax.set_ylabel("Min. explanation complexity c*")
    ax.set_xlabel("")
    ax.set_title("Distribution of minimum explanation complexity needed")

    ax.set_yticks(range(5))
    ax.set_yticklabels(
        ["c0\ntrend", "c1\ndir.", "c2\nmag.", "c3\ninter.", "c4\nfull"]
    )

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return path

### variante 3
def fig_c_star_boxplot(rows: list[dict], path: str | Path) -> Path:
    """symex Fig 4: violin + boxplot of c* per dataset."""

    from pathlib import Path

    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.patches import Patch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for row in rows:
        if row.get("converged") and int(row.get("c_star", -1)) >= 0:
            records.append(
                {
                    "dataset": row["dataset"],
                    "c_star": int(row["c_star"]),
                }
            )

    if not records:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Not enough data", ha="center", va="center")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        return path

    df = pd.DataFrame(records)

    datasets = sorted(df["dataset"].unique())

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.violinplot(
        data=df,
        x="dataset",
        y="c_star",
        order=datasets,
        palette=PALETTE,
        inner=None,
        cut=0,
        linewidth=1,
        saturation=0.9,
        ax=ax,
    )

    sns.boxplot(
        data=df,
        x="dataset",
        y="c_star",
        order=datasets,
        width=0.18,
        showfliers=False,
        boxprops={
            "facecolor": "white",
            "edgecolor": "#374151",
            "linewidth": 1.5,
        },
        medianprops={
            "color": "#111827",
            "linewidth": 2.5,
        },
        whiskerprops={
            "color": "#374151",
            "linewidth": 1.2,
        },
        capprops={
            "color": "#374151",
            "linewidth": 1.2,
        },
        ax=ax,
    )

    legend_handles = [
        Patch(
            facecolor=PALETTE[i % len(PALETTE)],
            edgecolor="none",
            label=dataset,
        )
        for i, dataset in enumerate(datasets)
    ]

    ax.legend(
        handles=legend_handles,
        title="Dataset",
        title_fontsize=13,
        fontsize=12,
        bbox_to_anchor=(0.5, -0.20),
        loc="upper center",
        ncol=min(4, len(datasets)),
        frameon=False,
    )

    ax.set_xticks([])
    ax.set_xlabel("")

    ax.set_ylabel("Min. explanation complexity c*")

    ax.set_yticks(range(5))
    ax.set_yticklabels(
        [
            "c0 trend",
            "c1 dir.",
            "c2 mag.",
            "c3 inter.",
            "c4 full",
        ]
    )

    ax.set_title(
        "Distribution of Minimum Explanation Complexity Needed",
        pad=15,
    )

    ax.grid(axis="y", alpha=0.25)

    sns.despine()

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return path



def fig_sr_vs_explanation_complexity(rows: list[dict], path: str | Path) -> tuple[Path, float]:
    """symex Fig 5: scatter of SR node count vs c* (converged runs only).
    Returns (path, pearson_r) — paper reports r=0.28."""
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
    colors = PALETTE
    for i, ds in enumerate(unique):
        mask = np.array([l == ds for l in labels])
        ax.scatter(xs_arr[mask], ys_arr[mask] + np.random.default_rng(i).uniform(-0.1, 0.1, mask.sum()),
                   s=60, alpha=0.75,edgecolors="white",linewidths=0.6, color=colors[i % len(colors)], label=ds)

    slope, intercept = np.polyfit(xs_arr, ys_arr, 1)
    xline = np.linspace(xs_arr.min(), xs_arr.max(), 50)
    ax.plot(xline, slope * xline + intercept, color="#111827", linestyle="--", linewidth=2,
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


def fig_ablation_ef_by_condition(rows: list[dict], path: str | Path) -> Path:
    """Ablation study (paper Table 4): grouped bar of mean EF per condition,
    one group per dataset, error bars over n_repeats runs.

    rows: ablation CSV rows (ablation.ABLATION_CSV_FIELDNAMES-shaped); rows
    with a non-empty error_message or ef_composite in (None, "", "nan") are
    excluded from the aggregation.
    """
    import math
    from collections import defaultdict

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    by_dataset_condition: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("error_message"):
            continue
        v = row.get("ef_composite")
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(v):
            continue
        by_dataset_condition[(row["dataset"], row["condition"])].append(v)

    conditions = [c for c in ["full", "no_validator", "single_pass", "no_bridge"]
                 if any(cond == c for _, cond in by_dataset_condition)]
    datasets = sorted({ds for ds, _ in by_dataset_condition})

    if not datasets or not conditions:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Not enough data", ha="center", va="center")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return path

    condition_labels = {
        "full": "FULL", "no_validator": "NO_VALIDATOR",
        "single_pass": "SINGLE_PASS", "no_bridge": "NO_BRIDGE",
    }

    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(datasets)), 5))
    x = np.arange(len(datasets))
    width = 0.8 / len(conditions)
    colors = PALETTE

    for i, condition in enumerate(conditions):
        means = [float(np.mean(by_dataset_condition[(d, condition)]))
                if by_dataset_condition[(d, condition)] else 0.0 for d in datasets]
        stds = [float(np.std(by_dataset_condition[(d, condition)]))
               if by_dataset_condition[(d, condition)] else 0.0 for d in datasets]
        offset = (i - (len(conditions) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3,
              label=condition_labels.get(condition, condition),
              color=colors[i % len(colors)], edgecolor="black")

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylabel("EF composite")
    ax.set_ylim(0, 1)
    ax.set_title("Ablation study: EF by condition")
    ax.legend(bbox_to_anchor=(0.5, -0.32), loc="upper center", ncol=len(conditions))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_bridge_effect(rows: list[dict], path: str | Path) -> Path:
    """Ablation Fig: paired dot-and-line plot of NO_BRIDGE vs FULL EF per instance.

    Each line connects one instance's NO_BRIDGE EF (left) to its FULL EF (right).
    Instances are grouped by dataset; the mean paired difference is annotated.

    rows: ablation CSV rows containing both 'full' and 'no_bridge' conditions.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    from collections import defaultdict

    # Index rows by (dataset, sr_fit_idx, instance_idx, repeat_idx).
    full_index: dict[tuple, float] = {}
    bridge_index: dict[tuple, float] = {}
    for row in rows:
        ef = row.get("ef_composite")
        if ef is None:
            continue
        key = (
            str(row.get("dataset", "")),
            int(row.get("sr_fit_idx", 0)),
            int(row.get("instance_idx", 0)),
            int(row.get("repeat_idx", 0)),
        )
        cond = row.get("condition", "")
        if cond == "full":
            full_index[key] = float(ef)
        elif cond == "no_bridge":
            bridge_index[key] = float(ef)

    shared_keys = sorted(set(full_index) & set(bridge_index))
    if not shared_keys:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No paired FULL / NO_BRIDGE rows found",
                ha="center", va="center", transform=ax.transAxes)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return path

    datasets = sorted({k[0] for k in shared_keys})
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(max(4, 3 * n_ds), 5),
                             sharey=True, squeeze=False)

    colors = PALETTE

    for col, ds in enumerate(datasets):
        ax = axes[0][col]
        ds_keys = [k for k in shared_keys if k[0] == ds]
        color = cmap(col % 10)

        for key in ds_keys:
            y_no = bridge_index[key]
            y_full = full_index[key]
            ax.plot([0, 1], [y_no, y_full], color=color, alpha=0.35, linewidth=0.8)
            ax.scatter([0, 1], [y_no, y_full], color=color, s=60, alpha=0.75,edgecolors="white",linewidths=0.6, zorder=3)

        diffs = np.array([full_index[k] - bridge_index[k] for k in ds_keys])
        mean_diff = float(diffs.mean())
        sign = "+" if mean_diff >= 0 else ""
        ax.set_title(ds, fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["NO_BRIDGE", "FULL"])
        ax.annotate(
            f"mean delta={sign}{mean_diff:.3f}",
            xy=(0.5, 0.04), xycoords="axes fraction",
            ha="center", fontsize=8, color="black",
        )
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        if col == 0:
            ax.set_ylabel("EF composite")

    fig.suptitle("Bridge effect: NO_BRIDGE vs FULL EF (paired by instance)", y=1.01)
    # Dummy legend entry for the line colour meaning.
    handles = [
        plt.Line2D([0], [0], color=colors[i % len(colors)], label=ds)
        for i, ds in enumerate(datasets)
    ]
    fig.legend(handles=handles, bbox_to_anchor=(0.5, -0.32), loc="upper center",
               ncol=min(4, len(datasets)))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_variance_decomposition(
    variance_dict: dict[str, dict],
    path: str | Path,
) -> Path:
    """symex Fig 6: grouped bar of SR-variance vs LLM-variance per dataset.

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
           color=PRIMARY,
           edgecolor="none",
           alpha=0.9,)
    ax.bar(x + width / 2, llm_vars, width, label="LLM variance (same expression)",
           color=ACCENT,
           edgecolor="none",
           alpha=0.9,)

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


def fig_accuracy_vs_verifiability(rows: list[dict], path: str | Path) -> Path:
    """Farrowing complexity sweep: MAE (test) vs convergence rate across maxsize.

    Identifies the crossover point where global convergence begins to drop as
    SR expressions are allowed more complexity (see complexity_sweep.py).
    `rows` are sweep result dicts (SWEEP_CSV_FIELDNAMES-shaped); "converged"
    may be a bool or a CSV-string ("True"/"False").
    """
    import math
    from collections import defaultdict

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    by_maxsize: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        try:
            by_maxsize[int(row["maxsize"])].append(row)
        except (KeyError, ValueError, TypeError):
            continue

    if not by_maxsize:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Not enough data", ha="center", va="center")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return path

    maxsizes = sorted(by_maxsize)
    mae_means, mae_stds, conv_rates = [], [], []
    for ms in maxsizes:
        group = by_maxsize[ms]
        maes = [v for v in (_safe_float(r.get("mae_test")) for r in group) if not math.isnan(v)]
        mae_means.append(float(np.mean(maes)) if maes else float("nan"))
        mae_stds.append(float(np.std(maes)) if maes else 0.0)
        n_converged = sum(1 for r in group if _as_bool(r.get("converged")))
        conv_rates.append(n_converged / len(group))

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax2 = ax1.twinx()

    ax1.errorbar(maxsizes, mae_means, yerr=mae_stds, marker="o", color=PRIMARY,
                capsize=4, label="MAE (test)", linewidth=2.5, markersize=6)
    ax1.set_xlabel("SR maxsize (expression complexity budget)")
    ax1.set_ylabel("MAE (test)", color=PRIMARY)
    ax1.tick_params(axis="y", labelcolor=PRIMARY)

    ax2.plot(maxsizes, conv_rates, marker="s", linestyle="--", color=SECONDARY,
             label="Convergence rate", linewidth=2.5, markersize=6)
    ax2.set_ylabel("Convergence rate", color=SECONDARY)
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(axis="y", labelcolor=SECONDARY)

    ax1.set_title("Accuracy vs verifiability across SR complexity")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
              bbox_to_anchor=(0.5, -0.22), loc="upper center", ncol=2)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def _safe_float(val) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _as_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")