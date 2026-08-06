"""VERITAS interactive test bench.

Run with:
    streamlit run interfaces/streamlit/app.py

All heavy computation is delegated to the three REST services:
  symex-api     :8000  — SR fitting + symex global explanation
  simpactx-api  :8001  — SHAP + prototypes + SIMPACT-X local explanation

This file has NO runtime imports from symex or simpactx.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp
import yaml
from sklearn.model_selection import train_test_split

from veritas.http_clients import SimpactxClient, SymexClient
from veritas.pipeline.evaluation import compute_metrics, read_csv, variance_decomposition
from veritas.schemas import (
    EFRequest,
    LocalExplainRequest,
    PrototypeItem,
    PrototypesRequest,
    SHAPRequest,
    SRExplainRequest,
    SRFitConfig,
    SRFitRequest,
)

REPO_ROOT  = Path(__file__).resolve().parents[3]
SPECS_PATH = REPO_ROOT / "config" / "dataset_specs.yaml"
RESULTS_DIR = REPO_ROOT / "data" / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


# ── Minimal dataset-spec loader (no symex dependency) ─────────────────────────────

@dataclass
class _DatasetSpec:
    name: str
    description: str
    domain_context: str
    source: str
    n_samples: int
    pysr_binary_ops: list[str]
    pysr_unary_ops: list[str]
    pysr_parsimony: float
    pysr_maxsize: int
    populations: int
    sklearn_dataset: str | None = None
    generator: str | None = None
    openml_name: str | None = None
    openml_id: int | None = None
    openml_version: int | None = None
    noise_std: float = 0.0
    drop_columns: list[str] = field(default_factory=list)
    target_column: str = "target"


def _load_specs(path: Path) -> list[_DatasetSpec]:
    raw = yaml.safe_load(path.read_text())
    specs = []
    for d in raw["datasets"]:
        specs.append(_DatasetSpec(
            name=d["name"],
            description=d.get("description", ""),
            domain_context=d.get("domain_context", ""),
            source=d.get("source", "sklearn"),
            n_samples=d.get("n_samples", 500),
            pysr_binary_ops=d.get("pysr_binary_ops", ["+", "-", "*"]),
            pysr_unary_ops=d.get("pysr_unary_ops", []),
            pysr_parsimony=d.get("pysr_parsimony", 0.0032),
            pysr_maxsize=d.get("pysr_maxsize", 20),
            populations=d.get("populations", 15),
            sklearn_dataset=d.get("sklearn_dataset"),
            generator=d.get("generator"),
            openml_name=d.get("openml_name"),
            openml_id=d.get("openml_id"),
            openml_version=d.get("openml_version"),
            noise_std=d.get("noise_std", 0.0),
            drop_columns=d.get("drop_columns", []),
            target_column=d.get("target_column", "target"),
        ))
    return specs


def _load_dataset(spec: _DatasetSpec, seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    n = spec.n_samples

    if spec.source == "sklearn":
        from sklearn import datasets as skds
        name = spec.sklearn_dataset
        if name == "diabetes":
            bunch = skds.load_diabetes()
            X, y = bunch.data[:n], bunch.target[:n]
            feature_names = list(bunch.feature_names)
        elif name == "friedman1":
            X, y = skds.make_friedman1(n_samples=n, noise=spec.noise_std, random_state=seed)
            feature_names = [f"x{i}" for i in range(X.shape[1])]
        elif name == "friedman2":
            X, y = skds.make_friedman2(n_samples=n, noise=spec.noise_std, random_state=seed)
            feature_names = [f"x{i}" for i in range(X.shape[1])]
        elif name == "california_housing":
            bunch = skds.fetch_california_housing()
            idx = rng.choice(len(bunch.data), size=min(n, len(bunch.data)), replace=False)
            X, y = bunch.data[idx], bunch.target[idx]
            feature_names = list(bunch.feature_names)
        else:
            raise ValueError(f"Unknown sklearn dataset: {name}")

    elif spec.source == "synthetic":
        if spec.generator == "polynomial":
            X = rng.uniform(-2, 2, (n, 3))
            y = 3*X[:,0]**3 - 2*X[:,0]**2*X[:,1] + X[:,1]**2 + 0.5*X[:,2]
            y += rng.normal(0, spec.noise_std, n)
            feature_names = ["x1", "x2", "x3"]
        elif spec.generator == "trigonometric":
            X = rng.uniform(0, 1, (n, 3))
            y = np.sin(2*np.pi*X[:,0]) + np.cos(np.pi*X[:,1]) - 0.5*np.sin(X[:,0]*X[:,1])
            y += rng.normal(0, spec.noise_std, n)
            feature_names = ["x1", "x2", "x3"]
        else:
            raise ValueError(f"Unknown generator: {spec.generator}")

    elif spec.source == "openml":
        from sklearn.datasets import fetch_openml
        kwargs: dict = {"as_frame": True}
        if spec.openml_id:
            kwargs["data_id"] = spec.openml_id
        elif spec.openml_name:
            kwargs["name"] = spec.openml_name
            if spec.openml_version:
                kwargs["version"] = spec.openml_version
        bunch = fetch_openml(**kwargs)
        df = bunch.frame.select_dtypes(include=[np.number]).dropna()
        if spec.drop_columns:
            df = df.drop(columns=[c for c in spec.drop_columns if c in df.columns])
        idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
        df = df.iloc[idx]
        target = spec.target_column
        feature_names = [c for c in df.columns if c != target]
        X = df[feature_names].to_numpy(dtype=float)
        y = df[target].to_numpy(dtype=float)

    else:
        raise ValueError(f"Unknown source: {spec.source}")

    return X, y, feature_names


def _adaptive_tau(y: np.ndarray) -> float:
    return max(1e-6, 0.02 * float(np.std(y)))


def _eval_expr_str(expression_str: str, feature_names: list[str], X: np.ndarray) -> np.ndarray:
    syms = {f"x{i}": sp.Symbol(f"x{i}") for i in range(len(feature_names))}
    syms.update({name: syms[f"x{i}"] for i, name in enumerate(feature_names)})
    expr = sp.sympify(expression_str, locals=syms)
    fn = sp.lambdify([syms[f"x{i}"] for i in range(len(feature_names))], expr, "numpy")
    return np.array(fn(*[X[:, i] for i in range(len(feature_names))]), dtype=float)


# ── Page config ──────────────────────────────────────────────────────────────────

st.set_page_config(page_title="VERITAS test bench", page_icon="🧬", layout="wide")

ss = st.session_state
ss.setdefault("data", None)
ss.setdefault("sr", None)
ss.setdefault("refinement", None)
ss.setdefault("shap", None)
ss.setdefault("prototypes", None)
ss.setdefault("local", None)
ss.setdefault("instance_idx", 0)

_SYMEX_URL    = os.environ.get("SYMEX_API_URL",    "http://localhost:8000")
_SIMPACTX_URL = os.environ.get("SIMPACTX_API_URL", "http://localhost:8001")


# ── Sidebar: service URLs + health ──────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧬 VERITAS")
    st.caption("Explainable symbolic regression test bench")

    st.subheader("Service URLs")
    symex_url    = st.text_input("symex-api",    value=_SYMEX_URL,    key="symex_url")
    simpactx_url = st.text_input("simpactx-api", value=_SIMPACTX_URL, key="simpactx_url")

    if st.button("Check health", use_container_width=True):
        sc  = SymexClient(symex_url)
        spc = SimpactxClient(simpactx_url)
        for label, ok in [("symex-api", sc.health()), ("simpactx-api", spc.health())]:
            (st.success if ok else st.error)(f"{label}: {'ok' if ok else 'UNREACHABLE'}")

    st.divider()
    st.subheader("SR settings")
    backend      = st.selectbox("Backend", ["pysr", "operon"])
    n_iterations = st.slider("Iterations", 5, 200, 40, step=5)
    sr_seed      = st.number_input("SR seed", value=0, step=1)
    data_seed    = st.number_input("Data seed", value=42, step=1)


def _symex_client()    -> SymexClient:    return SymexClient(ss.symex_url)
def _simpactx_client() -> SimpactxClient: return SimpactxClient(ss.simpactx_url)


# ── Tabs ──────────────────────────────────────────────────────────────────────────────

tab_data, tab_sr, tab_global, tab_local, tab_results = st.tabs([
    "📊 Data", "🧭 SR model", "🌍 Global explanation (symex refinement loop)",
    "🔍 Local explanation (SIMPACT-X)", "📈 Results & figures",
])


# ── 1. Data ───────────────────────────────────────────────────────────────────────────

def _store_data(X, y, feature_names, spec, test_size: float):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=int(data_seed)
    )
    ss.data = dict(
        X_train=X_tr, y_train=y_tr,
        X_test=X_te, y_test=y_te,
        feature_names=feature_names,
        domain_context=spec.domain_context if hasattr(spec, "domain_context") else "",
        spec=spec,
    )
    ss.sr = ss.refinement = ss.shap = ss.prototypes = ss.local = None


with tab_data:
    st.header("Dataset")
    source_mode = st.radio("Source", ["Configured dataset", "Upload CSV"], horizontal=True)
    test_size   = st.slider("Test split", 0.1, 0.5, 0.2, step=0.05)

    if source_mode == "Configured dataset":
        if not SPECS_PATH.exists():
            st.error(f"Dataset spec file not found: {SPECS_PATH}")
        else:
            specs      = _load_specs(SPECS_PATH)
            spec_names = [s.name for s in specs]
            chosen     = st.selectbox("Dataset", spec_names)
            spec       = next(s for s in specs if s.name == chosen)
            st.caption(spec.description)
            with st.expander("Domain context"):
                st.write(spec.domain_context)

            if st.button("Load dataset", type="primary"):
                with st.spinner(f"Loading {chosen}…"):
                    X, y, feature_names = _load_dataset(spec, seed=int(data_seed))
                _store_data(X, y, feature_names, spec, test_size)
                st.success(f"Loaded {len(X)} samples × {len(feature_names)} features.")

    else:
        uploaded = st.file_uploader("CSV file", type="csv")
        if uploaded is not None:
            df      = pd.read_csv(uploaded)
            numeric = df.select_dtypes(include=[np.number])
            dropped = sorted(set(df.columns) - set(numeric.columns))
            if dropped:
                st.warning(f"Ignoring non-numeric columns: {dropped}")
            st.dataframe(numeric.head(20), use_container_width=True)

            target_col     = st.selectbox("Target column", list(numeric.columns),
                                          index=len(numeric.columns) - 1)
            domain_context = st.text_area(
                "Domain context (used in every LLM prompt)",
                "Tabular regression dataset. Explain relationships cautiously.",
            )
            if st.button("Use this CSV", type="primary"):
                clean = numeric.dropna()
                y     = clean[target_col].to_numpy(dtype=float)
                feats = clean.drop(columns=[target_col])
                X     = feats.to_numpy(dtype=float)

                @dataclass
                class _AnonSpec:
                    domain_context: str = domain_context

                _store_data(X, y, list(feats.columns), _AnonSpec(), test_size)
                st.success(f"Loaded {len(X)} rows × {X.shape[1]} features (target: {target_col}).")

    if ss.data is not None:
        d = ss.data
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Train samples", len(d["X_train"]))
        c2.metric("Test samples",  len(d["X_test"]))
        c3.metric("Features",      len(d["feature_names"]))
        c4.metric("τ (adaptive)",  f"{_adaptive_tau(d['y_train']):.4g}")
        st.caption("Features: " + ", ".join(d["feature_names"]))


# ── 2. SR model ───────────────────────────────────────────────────────────────────────

with tab_sr:
    st.header("Symbolic regression")
    if ss.data is None:
        st.info("Load a dataset in the **Data** tab first.")
    else:
        d = ss.data
        if st.button(f"Fit SR ({backend}, {n_iterations} iterations)", type="primary"):
            spec = d.get("spec")
            sr_cfg = SRFitConfig(
                pysr_binary_ops=getattr(spec, "pysr_binary_ops", ["+", "-", "*", "/"]),
                pysr_unary_ops=getattr(spec, "pysr_unary_ops", []),
                pysr_parsimony=getattr(spec, "pysr_parsimony", 0.0032),
                pysr_maxsize=getattr(spec, "pysr_maxsize", 20),
                populations=getattr(spec, "populations", 15),
            )
            req = SRFitRequest(
                X_train=d["X_train"].tolist(),
                y_train=d["y_train"].tolist(),
                X_test=d["X_test"].tolist(),
                y_test=d["y_test"].tolist(),
                feature_names=d["feature_names"],
                sr_config=sr_cfg,
                seed=int(sr_seed),
                n_iterations=int(n_iterations),
                backend=backend,
            )
            with st.spinner("Fitting… (PySR may take a while on first run)"):
                try:
                    ss.sr = _symex_client().fit(req)
                except Exception as e:
                    st.error(f"symex-api error: {e}")
            ss.refinement = ss.shap = ss.prototypes = ss.local = None

        if ss.sr is not None:
            sr = ss.sr
            st.code(sr.expression_str, language="text")
            c1, c2, c3 = st.columns(3)
            c1.metric("R² train",   f"{sr.r2_train:.4f}")
            c2.metric("R² test",    f"{sr.r2_test:.4f}")
            c3.metric("Complexity", sr.complexity)

            try:
                y_pred = _eval_expr_str(
                    sr.expression_str, d["feature_names"], d["X_test"]
                )
                parity = pd.DataFrame({"actual": d["y_test"], "predicted": y_pred})
                st.scatter_chart(parity, x="actual", y="predicted", height=350)
            except Exception:
                st.caption("(Could not render parity plot for this expression.)")


# ── 3. Global explanation (symex refinement loop) ────────────────────────────────────

with tab_global:
    st.header("Global SR explanation — symex (1+1)-ES refinement loop")
    st.caption(
        "Explainer LLM describes the equation at increasing complexity c0–c4; "
        "validator LLM checks numerical equivalence (δ ≤ τ = 0.02·σ_y)."
    )
    if ss.sr is None:
        st.info("Fit an SR model in the **SR model** tab first.")
    else:
        d = ss.data
        if st.button("Run refinement loop", type="primary"):
            req = SRExplainRequest(
                expression_str=ss.sr.expression_str,
                feature_names=d["feature_names"],
                domain_context=d["domain_context"],
                X_train=d["X_train"].tolist(),
                y_train=d["y_train"].tolist(),
            )
            with st.spinner("Running explainer ↔ validator loop…"):
                try:
                    ss.refinement = _symex_client().explain(req)
                except Exception as e:
                    st.error(f"symex-api error: {e}")

        if ss.refinement is not None:
            ref = ss.refinement
            c1, c2, c3 = st.columns(3)
            c1.metric("Converged", "✅ yes" if ref.converged else "❌ no")
            c2.metric("c*", ref.c_star if ref.c_star >= 0 else "—")
            c3.metric("Latency", f"{ref.latency_s:.1f} s")

            tau = _adaptive_tau(d["y_train"])
            delta_map = {
                "c0": ref.delta_c0, "c1": ref.delta_c1, "c2": ref.delta_c2,
                "c3": ref.delta_c3, "c4": ref.delta_c4,
            }
            rows = []
            for level, delta in delta_map.items():
                if delta < 0:
                    status = "not reached"
                elif delta <= tau:
                    status = "✅ pass"
                else:
                    status = "❌ fail"
                rows.append({
                    "level": level,
                    "δ": "—" if delta < 0 else f"{delta:.4g}",
                    "τ": f"{tau:.4g}",
                    "status": status,
                })
            st.table(pd.DataFrame(rows))
            st.subheader("Explanation")
            st.write(ref.explanation or "_empty — all levels failed extraction_")


# ── 4. Local explanation (SHAP + prototypes + regeneration loop) ───────────────────

with tab_local:
    st.header("Local explanation — self-correcting regeneration loop")
    if ss.sr is None:
        st.info("Fit an SR model in the **SR model** tab first.")
    else:
        d            = ss.data
        feature_names = d["feature_names"]

        instance_idx = st.number_input(
            "Test instance index", 0, len(d["X_test"]) - 1,
            int(ss.instance_idx), step=1,
        )
        ss.instance_idx = int(instance_idx)
        instance = d["X_test"][int(instance_idx)]
        st.dataframe(
            pd.DataFrame([instance], columns=feature_names, index=["value"]),
            use_container_width=True,
        )

        col_cfg1, col_cfg2 = st.columns(2)
        use_validator = col_cfg1.checkbox("EF validator gate", value=True)
        max_rounds    = col_cfg2.slider("Max rounds", 1, 5, 3)

        if st.button("Compute SHAP + prototypes", type="primary"):
            shap_req = SHAPRequest(
                expression_str=ss.sr.expression_str,
                feature_names=feature_names,
                X_train=d["X_train"].tolist(),
                X_test=d["X_test"].tolist(),
                instance_idx=int(instance_idx),
                max_background=100,
            )
            proto_req = PrototypesRequest(
                X_train=d["X_train"].tolist(),
                y_train=d["y_train"].tolist(),
                instance=instance.tolist(),
                feature_names=feature_names,
                k=3,
                shap_local=ss.shap.local_values if ss.shap is not None else None,
            )
            with st.spinner("Computing SHAP values + prototypes…"):
                try:
                    spc        = _simpactx_client()
                    ss.shap       = spc.shap(shap_req)
                    ss.prototypes = spc.prototypes(proto_req)
                except Exception as e:
                    st.error(f"simpactx-api error: {e}")
            ss.local = None

        if ss.shap is not None:
            shap_res  = ss.shap
            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader("Local SHAP")
                st.bar_chart(pd.Series(shap_res.local_values), horizontal=True)
            with c_right:
                st.subheader("Global importance (mean |SHAP|)")
                st.bar_chart(pd.Series(shap_res.global_importance), horizontal=True)

            if ss.prototypes:
                with st.expander("Nearest prototypes"):
                    for p in ss.prototypes:
                        st.metric(
                            label=f"Prototype #{p.index} (distance {p.distance_to_instance:.2f})",
                            value=f"{p.target_value:.2f}",
                        )
                        feat_df = pd.DataFrame(
                            [p.feature_values],
                            index=["value"],
                        )
                        st.dataframe(feat_df, use_container_width=True)

            if st.button("Generate local explanation"):
                try:
                    predicted = float(
                        _eval_expr_str(ss.sr.expression_str, feature_names,
                                       d["X_test"][[int(instance_idx)]])[0]
                    )
                except Exception:
                    predicted = None

                sr_explanation = (
                    ss.refinement.explanation
                    if ss.refinement is not None and ss.refinement.converged
                    else None
                )
                if sr_explanation is None and ss.refinement is None:
                    st.warning(
                        "No converged global explanation — running without mechanistic "
                        "backbone. Run the **Global explanation** tab first."
                    )

                proto_items = [
                    PrototypeItem(
                        index=p.index,
                        feature_values=p.feature_values,
                        target_value=p.target_value,
                        distance_to_instance=p.distance_to_instance,
                    )
                    for p in (ss.prototypes or [])
                ]
                req = LocalExplainRequest(
                    shap_local=shap_res.local_values,
                    feature_names=feature_names,
                    domain_context=d["domain_context"],
                    instance_values={n: float(v) for n, v in zip(feature_names, instance)},
                    predicted_value=predicted,
                    use_validator=use_validator,
                    max_rounds=int(max_rounds),
                    sr_explanation=sr_explanation,
                    prototypes=proto_items,
                    top_k=3,
                )
                with st.spinner("Regeneration loop (explainer + EF validation)…"):
                    try:
                        ss.local = _simpactx_client().explain(req)
                    except Exception as e:
                        st.error(f"simpactx-api error: {e}")

        if ss.local is not None:
            local = ss.local
            c1, c2, c3 = st.columns(3)
            c1.metric("Converged",    "✅ yes" if local.converged else "❌ no")
            c2.metric("EF composite",
                      f"{local.ef.composite:.3f}" if local.ef else "—")
            c3.metric("Rounds", local.rounds_used)

            st.subheader("Explanation")
            st.write(local.explanation)

            if local.ef is not None:
                with st.expander("Explanation Fidelity breakdown"):
                    ef = local.ef
                    st.write(f"- Direction accuracy: **{ef.direction_accuracy:.3f}**")
                    st.write(f"- Top-{ef.k} coverage: **{ef.top_k_coverage:.3f}**")
                    st.write(f"- Rank correlation: **{ef.rank_correlation:.3f}**")
                    if ef.wrong_direction_features:
                        st.error(f"Wrong direction: {ef.wrong_direction_features}")
                    if ef.missing_top_k_features:
                        st.warning(f"Missing top-k: {ef.missing_top_k_features}")


# ── 5. Results & figures ─────────────────────────────────────────────────────────────────

with tab_results:
    st.header("Benchmark results")
    csv_files    = sorted(RESULTS_DIR.glob("*.csv")) if RESULTS_DIR.exists() else []
    uploaded_csv = st.file_uploader("...or upload a benchmark CSV", type="csv",
                                    key="results_csv")

    rows = None
    if uploaded_csv is not None:
        tmp = RESULTS_DIR / "_uploaded.csv"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(uploaded_csv.getvalue())
        rows = read_csv(tmp)
    elif csv_files:
        chosen_csv = st.selectbox("Benchmark CSV", [p.name for p in csv_files])
        rows = read_csv(RESULTS_DIR / chosen_csv)
    else:
        st.info(
            "No benchmark CSVs in `data/results/`. "
            "Run `veritas benchmark --dataset <name>` first, or upload a CSV."
        )

    if rows:
        st.metric("Total runs", len(rows))
        metrics = compute_metrics(rows)
        st.subheader("Per-dataset metrics")
        st.dataframe(
            pd.DataFrame(metrics).T.style.format(precision=3),
            use_container_width=True,
        )

        var_decomp = variance_decomposition(rows)
        st.subheader("Variance decomposition (SR vs LLM)")
        st.dataframe(
            pd.DataFrame(var_decomp).T.style.format(precision=3),
            use_container_width=True,
        )

        if st.button("Generate symex figures"):
            from veritas.pipeline.figures import (
                fig_c_star_boxplot,
                fig_cumulative_pass_rate,
                fig_sr_vs_explanation_complexity,
                fig_variance_decomposition,
            )
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            with st.spinner("Rendering…"):
                p1 = fig_cumulative_pass_rate(rows,  FIGURES_DIR / "cumulative_pass_rate.png")
                p2 = fig_c_star_boxplot(rows,         FIGURES_DIR / "c_star_boxplot.png")
                p3, pearson_r = fig_sr_vs_explanation_complexity(
                    rows, FIGURES_DIR / "sr_vs_explanation_complexity.png"
                )
                p4 = fig_variance_decomposition(
                    var_decomp, FIGURES_DIR / "variance_decomposition.png"
                )
            c1, c2 = st.columns(2)
            c1.image(str(p1), caption="Cumulative pass rate per complexity level")
            c2.image(str(p2), caption="c* distribution per dataset")
            c1.image(str(p3), caption=f"SR vs explanation complexity (r={pearson_r:.3f})")
            c2.image(str(p4), caption="Variance decomposition: SR vs LLM")