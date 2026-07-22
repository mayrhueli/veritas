# VERITAS

**Verified Explanation Refinement with Iterative Textual Adaptation for Symbolic modelsOrchestrator pipeline + Web UI for symex and simpactx.**

<img src="docs/logo.png" class="dark-light" align="left" width="200px" style="padding: 5px 20px 10px 20px;"/>

veritas chains [symex](https://github.com/mayrhueli/symex) (global SR explanation) and [simpactx](https://github.com/mayrhueli/simpact-x) (local SHAP explanation)
into a single end-to-end pipeline via HTTP. It also serves the built-in web UI
for interactive use and owns the docker-compose setup for the full system.

veritas has two installation modes:

| Mode | Command | Use case |
|---|---|---|
| **API / Web UI** | `pip install -e "."` | REST server + web UI only; symex/simpactx reached via HTTP |
| **Local pipeline** | `pip install -e ".[local]"` | In-process CLI and benchmarks; requires symex + simpactx installed |

The REST API (`veritas/api.py`) and Web UI communicate with symex and simpactx
**exclusively via HTTP** — no Python cross-imports. The local pipeline
(`pipeline/run_instance.py`, `pipeline/benchmark.py`) imports symex and simpactx
directly and is only needed for CLI/notebook use.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web UI (single-page app) |
| GET | `/ui/*` | Static UI assets (CSS, JS) |
| GET | `/health` | Liveness + upstream health (symex + simpactx) |
| POST | `/run` | Full pipeline: SR fit → ECXAI → SHAP → prototypes → local explanation |
| GET | `/docs` | OpenAPI documentation |

---

## Quick Start

**Install:**
```bash
pip install -e "."
```

**Run the API server (requires symex-api and simpactx-api to be reachable):**
```bash
SYMEX_API_URL=http://localhost:8000 \
SIMPACTX_API_URL=http://localhost:8001 \
uvicorn veritas.api:app --port 8002 --reload
# Open http://localhost:8002
```

**Start the full system with Docker Compose:**
```bash
cp infra/.env.example infra/.env
docker compose -f infra/docker-compose.yml up -d
# Open http://localhost:8002
```

**CLI:**
```bash
veritas health
veritas explain --dataset diabetes_linear --instance 0
veritas benchmark --dataset friedman1_nonlin --sr-fits 10 --llm-runs 5
```

**Run tests:**
```bash
pip install -e ".[dev]"
pytest
```

---

## Package Layout

```
veritas/
├── pipeline/
│   ├── run_instance.py     run_instance() — full pipeline for one test instance
│   ├── benchmark.py        run_benchmark() — n_sr_fits × n_llm_runs grid
│   ├── evaluation.py       compute_metrics(), variance_decomposition(), CSV I/O
│   ├── figures.py          Paper figures (cumulative pass rate, c* boxplot, …)
│   └── ablation.py         SIMPACT-X ablation study (HTTP-orchestrated, 5 conditions)
├── ui/
│   └── static/
│       ├── index.html      Single-page web app
│       ├── app.js          Frontend logic (vanilla JS, no framework)
│       └── style.css       Dark-theme design (CSS custom properties)
├── http_clients.py         SymexClient, SimpactxClient — HTTP with retry/backoff
├── schemas.py              Self-contained Pydantic schemas (no cross-package imports)
└── api.py                  FastAPI application (mounts /ui StaticFiles, serves UI)

interfaces/
└── cli/run.py              `veritas` CLI entry point

config/
└── dataset_specs.yaml      5 benchmark datasets (used by CLI and pipeline)

infra/
├── docker-compose.yml      Orchestrates all 6 containers
├── .env.example
└── llm/
    ├── explainer/Modelfile
    ├── validator/Modelfile
    └── local/Modelfile

tests/
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `SYMEX_API_URL` | `http://symex-api:8000` | symex service URL |
| `SIMPACTX_API_URL` | `http://simpactx-api:8001` | simpactx service URL |
| `API_TIMEOUT_SECONDS` | `600` | HTTP timeout for upstream calls |
| `API_MAX_RETRIES` | `3` | Retry attempts on upstream failure |

---

## `/run` Request Schema

```json
{
  "X_train": [[...], ...],
  "y_train": [...],
  "X_test":  [[...], ...],
  "y_test":  [...],
  "instance_idx": 0,
  "feature_names": ["age", "bmi", "bp"],
  "domain_context": "Medical prediction for diabetes progression.",
  "sr_config": {
    "pysr_binary_ops": ["+", "-", "*", "/"],
    "pysr_unary_ops": [],
    "pysr_parsimony": 0.0032,
    "pysr_maxsize": 20,
    "populations": 15
  },
  "run_config": {
    "sr_seed": 0,
    "n_iterations": 40,
    "backend": "pysr",
    "n_prototypes": 3,
    "use_ef_validator": true,
    "use_critic": true,
    "local_max_rounds": 3,
    "top_k_shap": 3
  }
}
```

## `/run` Response Schema

```json
{
  "sr_expression": "3*age - 2*bmi**2",
  "r2_test": 0.87,
  "sr_complexity": 7,
  "sr_explanation": "The model increases linearly with age ...",
  "c_star": 2,
  "sr_converged": true,
  "sr_latency_s": 4.2,
  "delta_per_level": {"delta_c0": 0.31, "delta_c1": 0.08, "delta_c2": 0.012, ...},
  "shap_global": {"age": 0.51, "bmi": 0.33, "bp": 0.16},
  "shap_local":  {"age": 0.42, "bmi": -0.18, "bp": 0.07},
  "prototypes": [...],
  "local_explanation": "For this 55-year-old patient ...",
  "local_ef": {"direction_accuracy": 0.9, "composite": 0.83, ...},
  "local_critic_score": 0.88,
  "local_rounds_used": 2,
  "local_converged": true,
  "local_latency_s": 3.1
}
```

---

## Web UI

The single-page app (`veritas/ui/static/`) is served directly by the FastAPI
process at port 8002 — no separate UI container is needed.

**Features:**
- CSV upload (drag & drop) with automatic column detection
- Train/test split in-browser (deterministic seeded shuffle)
- Instance selector for local explanation
- Run config panel (SR hyperparameters, pipeline flags)
- Results: SR expression, ECXAI delta bars, SHAP barcharts, prototype cards,
  local explanation text, EF metrics
- Health dashboard for all three services

**Extending the UI:** add fields to `RunResponse` in `veritas/schemas.py`,
then add the corresponding render block in `veritas/ui/static/app.js:renderResults()`.

---

## Docker Compose

`infra/docker-compose.yml` orchestrates six containers:

```
explainer      Ollama llama3-explainer   host:11434
validator      Ollama llama3-validator   host:11435
local-llm      Ollama llama3-local       host:11436
symex-api      symex/Dockerfile          host:8000
simpactx-api   simpactx/Dockerfile       host:8001
veritas-api    veritas/Dockerfile        host:8002  ← also serves Web UI
```

Each API service is built from its own module directory and Dockerfile:
```bash
# Build contexts:
symex-api:    context: ../../symex/    dockerfile: Dockerfile
simpactx-api: context: ../../simpactx/ dockerfile: Dockerfile
veritas-api:  context: ../             dockerfile: Dockerfile
```

---

## Benchmark Datasets (`config/dataset_specs.yaml`)

| Name | Formula |
|---|---|
| `diabetes_linear` | Linear model on UCI diabetes features |
| `friedman1_nonlin` | sin(πx₁x₂) + 20(x₃−0.5)² + 10x₄ + 5x₅ |
| `friedman2_complex` | √(x₁² + (x₂x₃ − 1/(x₂x₄))²) |
| `synthetic_poly` | 3x₁³ − 2x₁²x₂ + x₂² + 0.5x₃ |
| `synthetic_trig` | sin(2πx₁) + cos(πx₂) − 0.5sin(x₁x₂) |

---

## Benchmark CSV Schema

```
dataset, sr_fit_idx, llm_run_idx, sr_seed, sr_expression, sr_r2_test,
sr_complexity, c_star, converged, latency_s,
delta_c0, delta_c1, delta_c2, delta_c3, delta_c4
```

- `delta_cN = -1` — level not reached or extraction failed
- `c_star = -1` — did not converge within max complexity
- Separation of `sr_fit_idx` and `llm_run_idx` enables variance decomposition

---

## Ablation Study

`veritas/pipeline/ablation.py` evaluates five SIMPACT-X conditions by calling
simpactx via HTTP — no direct Python imports from simpactx.

| Condition | `use_validator` | `use_critic` | `max_rounds` |
|---|---|---|---|
| `full` | ✓ | ✓ | 3 |
| `no_critic` | ✓ | ✗ | 3 |
| `no_validator` | ✗ | ✓ | 3 |
| `single_pass` | ✓ | ✓ | 1 |
| `single_llm` | ✓ | ✓ | 3 |

For `no_validator`, EF is not used as a convergence gate but is always computed
post-hoc via `POST /ef` on the simpactx service and reported in the output.

```python
from veritas.pipeline.ablation import run_ablation, AblationCondition, ExplanationTask
from veritas.http_clients import SimpactxClient

client = SimpactxClient()
tasks = [ExplanationTask(dataset="diabetes", instance_idx=0, shap_local={...}, ...)]
rows = run_ablation(tasks, client=client)
```

Output CSV schema: `dataset, condition, repeat_idx, instance_idx,
ef_composite, ef_direction_accuracy, ef_top_k_coverage, ef_rank_correlation,
critic_score, rounds_used, converged, latency_s`

## Citing

If you are using VERITAS please cite:
```
TODO 
Elisabeth Mayrhuber, Ting Hu, and Stephan Winkler
JOURNAL PAPER (maybe vorher arxiv)
DOI: 12.3456/cool-stuff TODO!
```