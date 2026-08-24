"""End-to-end test for `veritas ablation`: one CLI call should produce the
raw results CSV, the per-condition summary CSV, a LaTeX table, and figures.

Real load_dataset/load_groups/grouped_train_test_split run unstubbed (a
tiny synthetic farrowing-shaped CSV, mirroring test_full_benchmark_farrowing.py).
fit_sr/refinement_loop and the simpactx-api HTTP client are replaced with
fast, deterministic stand-ins -- no PySR/Julia or live LLM/simpactx-api
service required to run this test.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field

import pytest

from tests.conftest import reimport_real_symex_and_veritas_pipeline


def _write_dataset_specs_yaml(tmp_path, csv_path):
    specs_path = tmp_path / "dataset_specs.yaml"
    specs_path.write_text(f"""
datasets:
  - name: farrowing
    description: test fixture
    source: csv
    csv_path: {csv_path}
    group_column: id
    domain_context: test domain context
    pysr_binary_ops: ["+", "-", "*"]
    pysr_unary_ops: ["square", "abs"]
    pysr_parsimony: 0.03
    pysr_maxsize: 20
    populations: 20
    target_column: target
""")
    return specs_path


def _write_farrowing_shaped_csv(tmp_path):
    csv_path = tmp_path / "farrowing_like.csv"
    lines = ["id,f1,f2,always_nan,target"]
    for sow in range(12):
        for t in range(4):
            lines.append(f"sow{sow},{0.1 * (sow + t)},{0.05 * t},,{10.0 - t}")
    csv_path.write_text("\n".join(lines) + "\n")
    return csv_path


@dataclass
class _FakeSR:
    expression_str: str = "f1 + f2"
    r2_train: float = 0.9
    r2_test: float = 0.85
    complexity: int = 3
    sympy_expr: object = None
    feature_names: list = field(default_factory=lambda: ["f1", "f2"])


@dataclass
class _FakeRefinement:
    explanation: str = "f1 and f2 increase the output"
    c_star: int = 1
    converged: bool = True
    latency_s: float = 0.1
    delta_c0: float = 0.01
    delta_c1: float = 0.01
    delta_c2: float = 0.01
    delta_c3: float = 0.01
    delta_c4: float = 0.01


class _FakeSHAPResponse:
    def __init__(self):
        self.local_values = {"f1": 0.3, "f2": 0.1}
        self.global_importance = {"f1": 0.3, "f2": 0.1}


class _FakeEFResponse:
    def __init__(self, composite=0.8):
        self.direction_accuracy = 0.8
        self.top_k_coverage = 0.8
        self.rank_correlation = 0.5
        self.composite = composite
        self.k = 2
        self.wrong_direction_features = []
        self.missing_top_k_features = []


class _FakeLocalExplainResponse:
    def __init__(self, use_validator):
        self.explanation = "f1 pushes the prediction up"
        self.ef = _FakeEFResponse() if use_validator else None
        self.rounds_used = 1
        self.converged = True
        self.latency_s = 0.05


class _FakeClients:
    explainer = None
    validator = None
    local = None


def _install_stubs(monkeypatch):
    import veritas.pipeline.ablation as ab
    from veritas.http_clients import SimpactxClient

    monkeypatch.setattr(ab, "fit_sr", lambda **kw: _FakeSR())
    monkeypatch.setattr(ab, "adaptive_tau", lambda y_train: 0.01)
    monkeypatch.setattr(ab, "sample_uniform_validation_grid",
                        lambda X_train, n=200: X_train[:min(n, len(X_train))])
    monkeypatch.setattr(ab, "refinement_loop", lambda **kw: _FakeRefinement())
    monkeypatch.setattr(ab, "evaluate_expr", lambda expr, X, names: X[:, 0])

    monkeypatch.setattr(SimpactxClient, "health", lambda self: True)
    monkeypatch.setattr(SimpactxClient, "shap", lambda self, req: _FakeSHAPResponse())
    monkeypatch.setattr(SimpactxClient, "prototypes", lambda self, req: [])
    monkeypatch.setattr(
        SimpactxClient, "explain",
        lambda self, req: _FakeLocalExplainResponse(req.use_validator),
    )
    monkeypatch.setattr(SimpactxClient, "compute_ef", lambda self, req: _FakeEFResponse())


class TestAblationCLI:
    def test_one_command_produces_all_paper_artifacts(self, tmp_path, monkeypatch):
        reimport_real_symex_and_veritas_pipeline()
        import veritas.interfaces.cli.run as cli_run

        _install_stubs(monkeypatch)
        monkeypatch.setattr(cli_run, "_build_clients", lambda: _FakeClients())

        data_csv = _write_farrowing_shaped_csv(tmp_path)
        specs_yaml = _write_dataset_specs_yaml(tmp_path, data_csv)

        out_csv = tmp_path / "ablation.csv"
        summary_csv = tmp_path / "ablation_summary.csv"
        latex_path = tmp_path / "ablation_table.tex"
        figures_dir = tmp_path / "figures"

        args = argparse.Namespace(
            dataset="farrowing", config=specs_yaml,
            sr_fits=1, n_instances=3, n_repeats=2, iterations=1, backend="pysr",
            conditions=None,
            csv=str(out_csv), summary_csv=str(summary_csv), latex=str(latex_path),
            out=str(figures_dir),
        )

        rc = cli_run.cmd_ablation(args)

        assert rc == 0, "a fully successful run should exit 0"

        # Raw results CSV: real rows, all four conditions represented.
        assert out_csv.exists()
        with open(out_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows, "expected at least one ablation row"
        assert all(r["error_message"] == "" for r in rows), (
            "no row should have failed in this stubbed run"
        )
        conditions_seen = {r["condition"] for r in rows}
        assert conditions_seen == {"full", "no_validator", "single_pass", "no_bridge"}
        assert all(0.0 <= float(r["ef_composite"]) <= 1.0 for r in rows)

        # Summary CSV.
        assert summary_csv.exists()
        with open(summary_csv, newline="", encoding="utf-8") as f:
            summary_rows = list(csv.DictReader(f))
        assert summary_rows
        assert {"dataset", "condition", "ef_mean", "ef_std", "n", "delta_ef_vs_full"} <= \
               set(summary_rows[0].keys())

        # LaTeX table: real content, not an empty stub.
        assert latex_path.exists()
        latex_text = latex_path.read_text(encoding="utf-8")
        assert r"\begin{table}" in latex_text
        assert r"\end{table}" in latex_text
        assert "farrowing" in latex_text
        assert "FULL" in latex_text and r"NO\_VALIDATOR" in latex_text

        # Figures: real, non-empty PNGs.
        fig1 = figures_dir / "fig_ablation_ef_by_condition.png"
        fig2 = figures_dir / "fig_ablation_bridge_effect.png"
        assert fig1.exists() and fig1.stat().st_size > 0
        assert fig2.exists() and fig2.stat().st_size > 0

    def test_unreachable_simpactx_api_fails_fast_with_clear_message(self, tmp_path, monkeypatch, capsys):
        reimport_real_symex_and_veritas_pipeline()
        import veritas.interfaces.cli.run as cli_run
        from veritas.http_clients import SimpactxClient

        monkeypatch.setattr(SimpactxClient, "health", lambda self: False)
        monkeypatch.setattr(cli_run, "_build_clients", lambda: _FakeClients())

        args = argparse.Namespace(
            dataset="all", config=cli_run.DEFAULT_CONFIG,
            sr_fits=1, n_instances=1, n_repeats=1, iterations=1, backend="pysr",
            conditions=None,
            csv=str(tmp_path / "ablation.csv"), summary_csv=str(tmp_path / "summary.csv"),
            latex=str(tmp_path / "table.tex"), out=str(tmp_path / "figures"),
        )
        rc = cli_run.cmd_ablation(args)
        assert rc == 1
        assert "simpactx-api not reachable" in capsys.readouterr().err