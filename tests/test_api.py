import json

import numpy as np
import pytest
from fakes import EXPRESSION, NAMES, FakeSimpactx, FakeSymex
from fastapi.testclient import TestClient

import veritas.api
import veritas.cli
from veritas.pipeline import expression_predictor

client = TestClient(veritas.api.app)

X = np.random.default_rng(0).uniform(0, 1, (60, 3))
Y = 2 * X[:, 0] - X[:, 1] + 0.5 * X[:, 2]
REQUEST = {
    "X_train": X[:48].tolist(), "y_train": Y[:48].tolist(),
    "X_test": X[48:].tolist(), "y_test": Y[48:].tolist(),
    "instance_idx": 2, "feature_names": NAMES, "domain_context": "ctx",
    "run_config": {"sr_seed": 97, "n_prototypes": 2},
}


@pytest.fixture
def services(monkeypatch):
    symex, simpactx = FakeSymex(), FakeSimpactx()
    monkeypatch.setattr(veritas.api, "symex", symex)
    monkeypatch.setattr(veritas.api, "simpactx", simpactx)
    return symex, simpactx


def test_health_reports_both_services(services):
    assert client.get("/health").json() == {
        "status": "ok", "service": "veritas",
        "upstream": {"symex": "ok", "simpactx": "unreachable"},
    }


def test_ui_is_served():
    assert "<title>" in client.get("/").text
    assert client.get("/ui/app.js").status_code == 200


def test_run_chains_the_services(services):
    symex, simpactx = services
    data = client.post("/run", json=REQUEST).json()

    fit, explain = symex.requests
    assert (fit.seed, fit.n_iterations, fit.backend) == (97, 40, "pysr")
    assert explain.expression_str == EXPRESSION
    shap, prototypes, local = simpactx.requests
    assert shap.instance_idx == 2
    assert (prototypes.k, prototypes.shap_local) == (2, None)
    assert prototypes.instance == X[50].tolist()
    assert local.sr_explanation == "global text"
    assert local.predicted_value == pytest.approx(Y[50])
    assert local.instance_values == dict(zip(NAMES, X[50].tolist(), strict=True))

    assert data["sr_expression"] == EXPRESSION
    assert data["c_star"] == 1
    assert data["delta_per_level"]["delta_c0"] is None
    assert data["local_explanation"] == "local text"
    assert data["local_ef"]["composite"] == 1.0
    # the expression is exactly the data-generating model
    assert data["mf"]["monotonicity"] == 1.0
    assert data["mf"]["rho_rank"] == pytest.approx(1.0)


def test_rejected_global_explanation_is_not_passed_on(services, monkeypatch):
    monkeypatch.setattr(veritas.api, "symex", FakeSymex(converged=False))
    client.post("/run", json=REQUEST)
    assert services[1].requests[-1].sr_explanation is None


def test_failing_service_gives_502(services, monkeypatch):
    def fail(req):
        raise RuntimeError("POST http://symex/fit failed after 3 attempts: down")

    monkeypatch.setattr(services[0], "fit", fail)
    r = client.post("/run", json=REQUEST)
    assert r.status_code == 502
    assert "symex/fit failed" in r.json()["detail"]


def test_mf_endpoint():
    body = {
        "expression_str": EXPRESSION, "feature_names": NAMES, "X": X.tolist(), "y": Y.tolist(),
        "shap_global": {"a": 0.9, "b": 0.5, "c": 0.2},
    }
    data = client.post("/mf", json=body).json()
    assert set(data["per_feature_monotonicity"]) == set(NAMES)
    assert 0 <= data["composite"] <= 1


def test_expression_predictor_accepts_names_and_positions():
    predict = expression_predictor("a * x1 + 1", ["a", "b"])
    assert predict(np.array([[1.0, 2.0], [3.0, 4.0]])).tolist() == [3.0, 13.0]


def test_cli_explain_prints_the_result(tmp_path, monkeypatch, capsys):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(REQUEST))
    monkeypatch.setattr(veritas.cli, "SymexClient", FakeSymex)
    monkeypatch.setattr(veritas.cli, "SimpactxClient", FakeSimpactx)
    monkeypatch.setattr("sys.argv", ["veritas", "explain", str(request)])
    veritas.cli.main()
    assert json.loads(capsys.readouterr().out)["local_explanation"] == "local text"