# VERITAS

**Verified Explanation Refinement with Iterative Textual Adaptation for Symbolic models.**

Orchestrator that combines a global and a local explanation of a regression
model into one pipeline.

<img src="docs/logo.png" class="dark-light" align="left" width="200px" style="padding: 5px 20px 10px 20px;"/>

veritas does no explaining itself. It calls two services over REST:

- [symex](https://github.com/mayrhueli/symex) fits a symbolic regression model and explains the
  equation; a validator LLM checks the text against the equation.
- [simpact-x](https://github.com/mayrhueli/simpact-x) explains a single prediction from SHAP values and
  similar training rows; the text is checked against the SHAP values.

For one instance, `POST /run` does:

1. fit the SR model (`symex /fit`)
2. global explanation (`symex /explain`)
3. SHAP values (`simpactx /shap`)
4. model fidelity (MF), computed in veritas
5. similar training rows (`simpactx /prototypes`)
6. local explanation (`simpactx /explain`)

The bridge between the two: if the validator accepted the global explanation,
it is passed to the local explanation as background.

Model fidelity asks whether the fitted model reflects the data, before its
explanations are trusted:

    MF = ((rho_pdp + 1) / 2 + monotonicity + (rho_rank + 1) / 2) / 3

- rho_pdp: partial dependence curves follow the binned target means
- monotonicity: partial dependence curves are monotone
- rho_rank: SHAP importance and permutation importance rank features alike

veritas has no Python dependency on symex or simpact-x. `veritas/schemas.py`
holds its own copy of their request and response models.

## Install

Python 3.10 or newer. Both services must be running (see their READMEs).

```bash
pip install -e .
export SYMEX_API_URL=http://localhost:8000
export SIMPACTX_API_URL=http://localhost:8001
uvicorn veritas.api:app --port 8002
```

Or in Docker:

```bash
cp infra/.env.example infra/.env
docker compose -f infra/docker-compose.yml up -d
```

## Usage

Web UI: open `http://localhost:8002`, upload a CSV, choose the target column.

Command line, without the veritas server:

```bash
veritas health
veritas explain request.json > result.json
```

`request.json` is a `/run` request:

```python
import json

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

data = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, random_state=42)
request = {
    "X_train": X_train.tolist(), "y_train": y_train.tolist(),
    "X_test": X_test.tolist(), "y_test": y_test.tolist(),
    "instance_idx": 0,
    "feature_names": list(data.feature_names),
    "domain_context": "Diabetes progression one year after baseline.",
    "sr_config": {"pysr_binary_ops": ["+", "-", "*"], "pysr_parsimony": 0.05, "pysr_maxsize": 10},
}
json.dump(request, open("request.json", "w"))
```

The same over REST:

| Method | Path | Does |
|---|---|---|
| GET | `/` | web UI |
| GET | `/health` | liveness, and whether both services are reachable |
| POST | `/run` | the pipeline above for one instance |
| POST | `/mf` | model fidelity of an expression on given data |

Request and response fields are in `veritas/schemas.py` and under `/docs`.

## Configuration

| Variable | Default |
|---|---|
| `SYMEX_API_URL` | `http://localhost:8000` |
| `SIMPACTX_API_URL` | `http://localhost:8001` |
| `API_TIMEOUT_SECONDS` | `600` |
| `API_MAX_RETRIES` | `3` |

## Tests

The tests replace both services by fakes.

```bash
pip install -e ".[dev]"
pytest
ruff check .
vulture
```

`tests/test_contract.py` compares the copied request and response models with
the ones in symex and simpact-x. It is skipped unless both are installed:

```bash
pip install -e ../symex -e ../simpact-x
pytest tests/test_contract.py
```

## Citing

If you are using VERITAS please cite:
```
Elisabeth Mayrhuber, Ting Hu, and Stephan Winkler
Paper currently under revision
for further details please contact the corredponding author: elisabeth.mayrhuber@fh-hagenberg.at
```
