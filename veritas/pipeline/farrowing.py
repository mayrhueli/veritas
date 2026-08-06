"""Farrowing prediction benchmark — data loading and time-series windowing.

All configuration is driven by ``config/farrowing_settings.yaml``.
The CSV data files are **not** bundled with the repository.

Two data sources are supported:

* ``source: preprocessed`` — a single merged CSV that already contains computed
  time features (trends, rolling means) plus static farm-management columns.
  ``load_farrowing_data`` performs a flat load; ``time_series.enabled`` is
  ignored because the features are pre-computed.

* ``source: raw`` — one CSV per sow (raw 1-minute accelerometer data, filename
  is the sow ID) plus a meta CSV with farm-management info.  ``load_farrowing_data``
  replicates the domain feature engineering from the original farrowing module:
  expanding-window means (24 h, 48 h, last 12 h, last 24 h), day/night means,
  linear-regression slopes, and static meta features.  Samples are produced at
  ``step_minutes`` intervals over the last ``days_before`` days before farrowing.

Typical usage
-------------
    from veritas.pipeline.farrowing import FarrowingSettings, load_farrowing_data

    # Preprocessed single-CSV mode:
    settings = FarrowingSettings.from_yaml()
    X, y, feature_names, groups = load_farrowing_data(settings)

    # Raw per-sow mode with on-the-fly feature engineering:
    settings.data.source = "raw"
    settings.data.raw_data_dir = "data/raw/filtered 1 minute data/"
    settings.data.meta_csv_path = "data/features/full_meta_new.csv"
    X, y, feature_names, groups = load_farrowing_data(settings)

    # Paper complexity sweep (either source):
    from veritas.pipeline.farrowing import run_farrowing_sweep
    rows = run_farrowing_sweep(settings, clients, output_csv="results/sweep.csv")
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Default path to the settings file — relative to this module's location.
_DEFAULT_SETTINGS_PATH = Path(__file__).parents[3] / "config" / "farrowing_settings.yaml"

# Minutes in common time windows (matching original farrowing module conventions).
_DAY = 1440
_HALF_DAY = 720
_TWO_DAYS = 2880


# ── Settings dataclasses ────────────────────────────────────────────────────────────────────────

@dataclass
class DataSettings:
    source: str = "preprocessed"           # "preprocessed" | "raw"
    csv_path: str = "data/farrowing.csv"   # preprocessed: single merged CSV
    raw_data_dir: Optional[str] = None     # raw: directory of per-sow CSVs
    meta_csv_path: Optional[str] = None    # raw: farm-management meta CSV
    days_before: int = 2                   # raw: days before farrowing to include
    step_minutes: int = 60                 # raw: stride between feature points
    full_tsfel_features: bool = False      # raw: add TSFEL statistical features (slow)
    group_column: str = "id"               # "sow_id litter_number" composite
    time_column: Optional[str] = None
    target_column: str = "target"          # hours to farrowing
    drop_columns: list[str] = field(default_factory=list)


@dataclass
class TimeSeriesSettings:
    """Sliding-window aggregation for the *preprocessed* source.

    Ignored when ``data.source == "raw"`` because features are computed
    on-the-fly in the raw pipeline.
    """
    enabled: bool = False
    window_size: int = 12
    window_step: int = 1
    aggregations: list[str] = field(default_factory=lambda: ["mean", "std", "slope"])
    min_fill_fraction: float = 0.8


@dataclass
class SplitSettings:
    test_size: float = 0.2
    seed: int = 42


@dataclass
class SRSettings:
    binary_ops: list[str] = field(default_factory=lambda: ["+", "-", "*"])
    unary_ops: list[str] = field(default_factory=lambda: ["square", "abs"])
    parsimony: float = 0.03
    maxsize: int = 20
    populations: int = 20


@dataclass
class SweepSettings:
    maxsize_values: list[int] = field(default_factory=lambda: [10, 15, 20, 25, 30, 40])
    n_sr_fits: int = 5
    n_llm_runs: int = 3
    n_iterations: int = 40


@dataclass
class FarrowingSettings:
    data: DataSettings = field(default_factory=DataSettings)
    time_series: TimeSeriesSettings = field(default_factory=TimeSeriesSettings)
    split: SplitSettings = field(default_factory=SplitSettings)
    sr: SRSettings = field(default_factory=SRSettings)
    sweep: SweepSettings = field(default_factory=SweepSettings)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "FarrowingSettings":
        """Load settings from YAML; falls back to defaults for any missing key."""
        import yaml

        yaml_path = Path(path) if path else _DEFAULT_SETTINGS_PATH
        if not yaml_path.exists():
            return cls()

        with open(yaml_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        def _get(section: dict, key: str, default):
            return section.get(key, default) if section else default

        d = raw.get("data", {}) or {}
        ts = raw.get("time_series", {}) or {}
        sp = raw.get("split", {}) or {}
        sr = raw.get("sr", {}) or {}
        sw = raw.get("sweep", {}) or {}

        return cls(
            data=DataSettings(
                source=_get(d, "source", "preprocessed"),
                csv_path=_get(d, "csv_path", "data/farrowing.csv"),
                raw_data_dir=_get(d, "raw_data_dir", None),
                meta_csv_path=_get(d, "meta_csv_path", None),
                days_before=_get(d, "days_before", 2),
                step_minutes=_get(d, "step_minutes", 60),
                full_tsfel_features=_get(d, "full_tsfel_features", False),
                group_column=_get(d, "group_column", "id"),
                time_column=_get(d, "time_column", None),
                target_column=_get(d, "target_column", "target"),
                drop_columns=_get(d, "drop_columns", []) or [],
            ),
            time_series=TimeSeriesSettings(
                enabled=_get(ts, "enabled", False),
                window_size=_get(ts, "window_size", 12),
                window_step=_get(ts, "window_step", 1),
                aggregations=_get(ts, "aggregations", ["mean", "std", "slope"]),
                min_fill_fraction=_get(ts, "min_fill_fraction", 0.8),
            ),
            split=SplitSettings(
                test_size=_get(sp, "test_size", 0.2),
                seed=_get(sp, "seed", 42),
            ),
            sr=SRSettings(
                binary_ops=_get(sr, "binary_ops", ["+", "-", "*"]),
                unary_ops=_get(sr, "unary_ops", ["square", "abs"]),
                parsimony=_get(sr, "parsimony", 0.03),
                maxsize=_get(sr, "maxsize", 20),
                populations=_get(sr, "populations", 20),
            ),
            sweep=SweepSettings(
                maxsize_values=_get(sw, "maxsize_values", [10, 15, 20, 25, 30, 40]),
                n_sr_fits=_get(sw, "n_sr_fits", 5),
                n_llm_runs=_get(sw, "n_llm_runs", 3),
                n_iterations=_get(sw, "n_iterations", 40),
            ),
        )


# ── Data loading ─────────────────────────────────────────────────────────────────────────

def load_farrowing_data(
    settings: FarrowingSettings | None = None,
    yaml_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    """Load the farrowing dataset and return ``(X, y, feature_names, groups)``.

    Dispatches based on ``settings.data.source``:

    * ``"preprocessed"`` — single merged CSV, flat load (or sliding-window if
      ``settings.time_series.enabled`` is True and ``time_column`` is set).
    * ``"raw"`` — per-sow CSV directory; on-the-fly domain feature engineering
      replicating the original farrowing module.  ``time_series`` is ignored.

    ``groups`` is a 1-D array of sow IDs aligned with X and y, suitable for
    :func:`~veritas.pipeline.grouped_split.grouped_train_test_split`.

    Raises
    ------
    FileNotFoundError
        When a required data file is missing.
    ValueError
        When required columns are absent or ``source`` is unknown.
    """
    if settings is None:
        settings = FarrowingSettings.from_yaml(yaml_path)

    source = settings.data.source
    if source == "preprocessed":
        return _load_preprocessed(settings)
    if source == "raw":
        return _load_raw(settings)
    raise ValueError(
        f"Unknown data.source {source!r}. Choose 'preprocessed' or 'raw'."
    )


# ── Preprocessed source ────────────────────────────────────────────────────────────────────────

def _load_preprocessed(
    settings: FarrowingSettings,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    import pandas as pd

    csv_path = _resolve_path(settings.data.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Farrowing CSV not found: {csv_path}\n"
            f"Update 'data.csv_path' in {_DEFAULT_SETTINGS_PATH} "
            "or pass a FarrowingSettings object with the correct path."
        )

    df = pd.read_csv(csv_path)
    _validate_columns(df, settings)

    if settings.time_series.enabled:
        return _load_with_windowing(df, settings)
    return _load_flat(df, settings)


def _validate_columns(df, settings: FarrowingSettings) -> None:
    required = [settings.data.target_column]
    if settings.data.group_column:
        required.append(settings.data.group_column)
    if settings.time_series.enabled and settings.data.time_column:
        required.append(settings.data.time_column)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Required column(s) missing from CSV: {missing}. "
            f"Available: {list(df.columns)}"
        )


def _feature_columns(df, settings: FarrowingSettings) -> list[str]:
    exclude = {settings.data.target_column}
    if settings.data.group_column:
        exclude.add(settings.data.group_column)
    if settings.data.time_column:
        exclude.add(settings.data.time_column)
    for col in settings.data.drop_columns:
        exclude.add(col)
    return [c for c in df.columns if c not in exclude and df[c].dtype.kind in "fiu"]


def _load_flat(
    df,
    settings: FarrowingSettings,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    feat_cols = _feature_columns(df, settings)
    target_col = settings.data.target_column
    group_col = settings.data.group_column

    keep_cols = feat_cols + [target_col] + ([group_col] if group_col else [])
    df_clean = df[keep_cols].dropna(subset=feat_cols + [target_col])

    X = df_clean[feat_cols].to_numpy(dtype=float)
    y = df_clean[target_col].to_numpy(dtype=float)
    groups = df_clean[group_col].to_numpy() if group_col else None
    return X, y, feat_cols, groups


def _load_with_windowing(
    df,
    settings: FarrowingSettings,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    """Sliding-window aggregation over the preprocessed CSV.

    Feature names: ``{feature}_{aggregation}`` (e.g. ``lying_mean``).
    Target is the value in the last row of each window.
    """
    feat_cols = _feature_columns(df, settings)
    target_col = settings.data.target_column
    group_col = settings.data.group_column
    time_col = settings.data.time_column
    ts = settings.time_series

    if not time_col:
        raise ValueError("time_series.enabled=true requires a time_column in settings.")

    agg_names = [f"{feat}_{agg}" for feat in feat_cols for agg in ts.aggregations]
    rows_X: list[np.ndarray] = []
    rows_y: list[float] = []
    rows_g: list = []

    groups_iter = df[group_col].unique() if group_col else [None]
    for sow_id in groups_iter:
        sow_df = (
            df[df[group_col] == sow_id].sort_values(time_col).reset_index(drop=True)
            if sow_id is not None
            else df.sort_values(time_col).reset_index(drop=True)
        )
        n, w, step = len(sow_df), ts.window_size, ts.window_step
        for start in range(0, n - w + 1, step):
            window = sow_df.iloc[start: start + w]
            feat_data = window[feat_cols]
            if feat_data.notna().values.mean() < ts.min_fill_fraction:
                continue
            vec = _aggregate_window(feat_data, feat_cols, ts.aggregations)
            target_val = sow_df.iloc[start + w - 1][target_col]
            if np.isnan(float(target_val)):
                continue
            rows_X.append(vec)
            rows_y.append(float(target_val))
            if sow_id is not None:
                rows_g.append(sow_id)

    if not rows_X:
        raise RuntimeError(
            "Windowing produced no valid samples. Check window_size, "
            "min_fill_fraction, and that the CSV has enough rows per sow."
        )
    return np.stack(rows_X), np.array(rows_y), agg_names, (np.array(rows_g) if rows_g else None)


def _aggregate_window(feat_data, feat_cols, aggregations) -> np.ndarray:
    parts: list[np.ndarray] = []
    for agg in aggregations:
        if agg == "mean":
            vals = feat_data.mean(axis=0).to_numpy(dtype=float)
        elif agg == "std":
            vals = feat_data.std(axis=0, ddof=1).fillna(0).to_numpy(dtype=float)
        elif agg == "slope":
            vals = _compute_slopes(feat_data)
        else:
            raise ValueError(f"Unknown aggregation '{agg}'. Supported: mean, std, slope.")
        parts.append(vals)
    vec = np.concatenate(parts)
    return np.where(np.isfinite(vec), vec, 0.0)


def _compute_slopes(feat_data) -> np.ndarray:
    n = len(feat_data)
    t = np.arange(n, dtype=float)
    t -= t.mean()
    t_sq_sum = (t ** 2).sum()
    if t_sq_sum == 0:
        return np.zeros(feat_data.shape[1])
    slopes = []
    for col in feat_data.columns:
        vals = feat_data[col].to_numpy(dtype=float)
        valid = np.isfinite(vals)
        if valid.sum() < 2:
            slopes.append(0.0)
        else:
            tv, vv = t[valid], vals[valid]
            slopes.append(float(((tv * (vv - vv.mean())).sum()) / ((tv ** 2).sum())))
    return np.array(slopes)


# ── Raw per-sow source ──────────────────────────────────────────────────────────────────────────────

def _load_raw(
    settings: FarrowingSettings,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    """Load raw per-sow accelerometer CSVs and compute domain features.

    Replicates the feature engineering from the original farrowing prediction
    module:

    * ``mean_24h``, ``mean_48h`` — activity means over the first 24 h / 48 h
      (baseline, guaranteed pre-nest-building).
    * ``mean_last_12h``, ``mean_last_24h`` — means over the last 12 h / 24 h
      of data seen so far (expanding window).
    * ``mean_day`` (10:00–18:00), ``mean_night`` (22:00–04:00) — circadian
      baseline from the first full day.
    * ``trend_12h``, ``trend_24h`` — OLS slope of accelerometer signal over
      the last 12 h / 24 h.
    * Static meta features — any numeric columns in the meta CSV (pen type,
      crating info, etc.), joined on sow ID (filename stem).

    Samples are produced at ``step_minutes`` intervals over the last
    ``days_before`` days before farrowing.  Target = remaining minutes.
    """
    import pandas as pd

    d = settings.data
    raw_dir = _resolve_path(d.raw_data_dir)
    meta_path = _resolve_path(d.meta_csv_path)

    if raw_dir is None or not raw_dir.exists():
        raise FileNotFoundError(
            f"raw_data_dir not found: {raw_dir}\n"
            f"Set 'data.raw_data_dir' in {_DEFAULT_SETTINGS_PATH}."
        )

    # Load meta CSV if provided.
    meta_df: "pd.DataFrame | None" = None
    meta_numeric_cols: list[str] = []
    if meta_path is not None:
        if not meta_path.exists():
            raise FileNotFoundError(
                f"meta_csv_path not found: {meta_path}\n"
                f"Set 'data.meta_csv_path' in {_DEFAULT_SETTINGS_PATH}."
            )
        meta_df = pd.read_csv(meta_path, sep=None, engine="python", index_col=0)
        meta_df.index = meta_df.index.astype(str).str.strip()
        farrowing_col = _find_column(
            meta_df,
            ["start_farrowing", "farrowing_time", "Datetime.of.sows.farrowing"],
        )
        if farrowing_col:
            meta_df["_farrowing_time"] = pd.to_datetime(
                meta_df[farrowing_col], format="mixed"
            )
        meta_numeric_cols = [
            c for c in meta_df.columns
            if c != "_farrowing_time" and meta_df[c].dtype.kind in "fiu"
        ]

    rows_X: list[dict] = []
    rows_y: list[float] = []
    rows_g: list[str] = []

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in raw_data_dir: {raw_dir}")

    for csv_file in csv_files:
        sow_id = csv_file.stem  # filename without extension

        df = pd.read_csv(csv_file)
        if "timestamp" not in df.columns or "Acc" not in df.columns:
            continue

        df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Farrowing time: prefer meta CSV, fall back to last timestamp.
        if (
            meta_df is not None
            and sow_id in meta_df.index
            and "_farrowing_time" in meta_df.columns
        ):
            farrowing_time = meta_df.loc[sow_id, "_farrowing_time"]
        else:
            farrowing_time = df["timestamp"].iloc[-1]

        farrowing_idx_arr = df.index[df["timestamp"] >= farrowing_time].tolist()
        farrowing_idx = farrowing_idx_arr[0] if farrowing_idx_arr else len(df) - 1

        window_start_idx = max(0, farrowing_idx - d.days_before * _DAY)
        sample_indices = list(range(window_start_idx, farrowing_idx, d.step_minutes))
        if not sample_indices:
            continue

        # Static meta features for this sow.
        meta_row: dict[str, float] = {}
        if meta_df is not None and sow_id in meta_df.index:
            for col in meta_numeric_cols:
                try:
                    meta_row[col] = float(meta_df.loc[sow_id, col])
                except (ValueError, TypeError):
                    pass

        for idx in sample_indices:
            series = df.iloc[: idx + 1]
            remaining_min = (
                pd.Timedelta(farrowing_time - series["timestamp"].iloc[-1]).total_seconds() / 60
            )
            if remaining_min <= 0:
                continue

            feats = _compute_raw_features(series, d.full_tsfel_features)
            feats.update(meta_row)
            rows_X.append(feats)
            rows_y.append(remaining_min)
            rows_g.append(sow_id)

    if not rows_X:
        raise RuntimeError(
            "Raw loading produced no samples. Check raw_data_dir, meta_csv_path, "
            "and that CSVs contain 'timestamp' and 'Acc' columns."
        )

    feature_df = pd.DataFrame(rows_X).select_dtypes(include=[float, int])
    feature_df = feature_df.ffill().fillna(0)
    feature_names = list(feature_df.columns)

    return feature_df.to_numpy(dtype=float), np.array(rows_y), feature_names, np.array(rows_g)


def _compute_raw_features(series, full_tsfel: bool = False) -> dict[str, float]:
    """Compute domain features from the accelerometer series up to the current point."""
    import pandas as pd
    from scipy.stats import linregress

    acc = series["Acc"]
    ts = series["timestamp"]
    start = ts.min()

    mean_24h = float(acc.iloc[:_DAY].mean())
    mean_48h = float(acc.iloc[:_TWO_DAYS].mean())

    # Day/night means anchored to the first full day of the recording.
    day1 = pd.Timestamp(start.date()) + pd.DateOffset(days=1)
    night_start = day1.replace(hour=22)
    night_end = (day1 + pd.DateOffset(days=1)).replace(hour=4)
    day_start = day1.replace(hour=10)
    day_end = day1.replace(hour=18)

    night_mask = (ts >= night_start) & (ts <= night_end)
    day_mask = (ts >= day_start) & (ts <= day_end)
    mean_night = float(acc[night_mask].mean()) if night_mask.any() else float("nan")
    mean_day = float(acc[day_mask].mean()) if day_mask.any() else float("nan")

    mean_last_12h = float(acc.iloc[-_HALF_DAY:].mean())
    mean_last_24h = float(acc.iloc[-_DAY:].mean())

    def _slope(window_acc) -> float:
        if len(window_acc) < 2:
            return 0.0
        try:
            idx = np.arange(len(window_acc), dtype=float)
            return float(linregress(idx, window_acc.values).slope)
        except Exception:
            return 0.0

    trend_12h = _slope(acc.iloc[-_HALF_DAY:])
    trend_24h = _slope(acc.iloc[-_DAY:])

    feats: dict[str, float] = {
        "mean_24h": mean_24h,
        "mean_48h": mean_48h,
        "mean_day": mean_day,
        "mean_night": mean_night,
        "mean_last_12h": mean_last_12h,
        "mean_last_24h": mean_last_24h,
        "trend_12h": trend_12h,
        "trend_24h": trend_24h,
    }

    if full_tsfel:
        try:
            import tsfel
            cfg = tsfel.get_features_by_domain(domain="statistical")
            extracted = tsfel.time_series_features_extractor(cfg, acc, fs=None)
            for col in extracted.columns:
                feats[f"tsfel_{col}"] = float(extracted[col].iloc[0])
        except ImportError:
            pass  # tsfel optional — skip silently

    return feats


def _find_column(df, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _resolve_path(path_str: str | None) -> Path | None:
    if path_str is None:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        repo_root = Path(__file__).parents[3]
        p = repo_root / p
    return p


# ── Paper analysis: convenience sweep wrapper ─────────────────────────────────────────────────────────

def run_farrowing_sweep(
    settings: FarrowingSettings | None = None,
    clients: Any = None,
    yaml_path: str | Path | None = None,
    output_csv: str | Path | None = None,
    sweep_config: Any | None = None,
) -> list[dict]:
    """Load farrowing data and run the complexity sweep — one call for the paper.

    Works with either ``source: preprocessed`` or ``source: raw``.
    Groups drive the sow-level train/test split (no data leakage).

    Parameters
    ----------
    settings:
        ``FarrowingSettings`` instance; loaded from YAML if not provided.
    clients:
        ``veritas.pipeline.run_instance.Clients`` with ``explainer`` and
        ``validator`` fields.
    yaml_path:
        Path to a custom settings YAML (used only when ``settings`` is None).
    output_csv:
        If provided, results are written incrementally and already-completed
        maxsize values are skipped on resume.
    sweep_config:
        ``SweepConfig`` instance; overrides sweep settings from YAML.

    Returns
    -------
    list[dict]
        One dict per (maxsize, sr_fit, llm_run) combination.
    """
    from veritas.pipeline.complexity_sweep import SweepConfig, run_complexity_sweep

    if settings is None:
        settings = FarrowingSettings.from_yaml(yaml_path)

    X, y, feature_names, groups = load_farrowing_data(settings)
    spec = make_dataset_spec(settings)

    if sweep_config is None:
        sw = settings.sweep
        sweep_config = SweepConfig(
            maxsize_values=tuple(sw.maxsize_values),
            n_sr_fits=sw.n_sr_fits,
            n_llm_runs=sw.n_llm_runs,
            n_iterations=sw.n_iterations,
            test_size=settings.split.test_size,
            data_seed=settings.split.seed,
        )

    return run_complexity_sweep(
        spec=spec,
        clients=clients,
        config=sweep_config,
        output_csv=output_csv,
        arrays=(X, y, feature_names, groups),
    )


# ── Convenience: build a DatasetSpec for symex / complexity_sweep ──────────────────────────────

def make_dataset_spec(settings: FarrowingSettings | None = None,
                      yaml_path: str | Path | None = None):
    """Return a symex ``DatasetSpec`` configured from ``FarrowingSettings``.

    Example
    -------
        from veritas.pipeline.farrowing import run_farrowing_sweep
        rows = run_farrowing_sweep(clients=clients, output_csv="sweep.csv")
    """
    from symex.sr.dataset_spec import DatasetSpec

    if settings is None:
        settings = FarrowingSettings.from_yaml(yaml_path)

    return DatasetSpec(
        name="farrowing",
        description=(
            "Precision-livestock dataset: accelerometer and farm-management features "
            "from sows, predicting remaining time to farrowing (hours) in the "
            "last ~14 h before parturition."
        ),
        source="csv",
        csv_path=settings.data.csv_path,
        group_column=settings.data.group_column,
        time_column=settings.data.time_column,
        window_size=settings.time_series.window_size if settings.time_series.enabled else None,
        window_step=settings.time_series.window_step,
        drop_columns=settings.data.drop_columns,
        n_samples=None,
        noise_std=0.0,
        domain_context=(
            "Precision-livestock dataset predicting remaining time to farrowing in "
            "hours. Features are derived from accelerometer readings (mean, std, trend, "
            "FFT energy, autocorrelation) and farm-management records (body condition, "
            "injury scores, crating info) for gestating sows. Activity increases in the "
            "last 14 h before parturition are the primary predictors. The group column "
            "'id' encodes sow+litter and must be preserved across train/test splits to "
            "avoid data leakage."
        ),
        pysr_binary_ops=settings.sr.binary_ops,
        pysr_unary_ops=settings.sr.unary_ops,
        pysr_parsimony=settings.sr.parsimony,
        pysr_maxsize=settings.sr.maxsize,
        populations=settings.sr.populations,
        target_column=settings.data.target_column,
    )