"""HTTP clients for veritas to call symex and simpactx REST APIs.

Environment variables
---------------------
SYMEX_API_URL    base URL of the symex service   (default: http://symex-api:8000)
SIMPACTX_API_URL base URL of the simpactx service (default: http://simpactx-api:8001)
"""
from __future__ import annotations

import os
import time

import requests

from veritas.schemas import (
    EFRequest,
    EFResponse,
    LocalExplainRequest,
    LocalExplainResponse,
    PrototypeItem,
    PrototypesRequest,
    RefinementResponse,
    SHAPRequest,
    SHAPResponse,
    SRExplainRequest,
    SRFitConfig,
    SRFitRequest,
    SRResultResponse,
)

_SYMEX_URL    = os.environ.get("SYMEX_API_URL",    "http://symex-api:8000")
_SIMPACTX_URL = os.environ.get("SIMPACTX_API_URL", "http://simpactx-api:8001")

_TIMEOUT   = int(os.environ.get("API_TIMEOUT_SECONDS", "600"))
_MAX_RETRY = int(os.environ.get("API_MAX_RETRIES",     "3"))


def _post(url: str, payload: dict) -> dict:
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRY):
        try:
            resp = requests.post(url, json=payload, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < _MAX_RETRY - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"POST {url} failed after {_MAX_RETRY} attempts: {last_exc}")


# ── symex client ───────────────────────────────────────────────────────────────

class SymexClient:
    """Thin client for the symex API service."""

    def __init__(self, base_url: str = _SYMEX_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def fit(self, req: SRFitRequest) -> SRResultResponse:
        data = _post(f"{self.base_url}/fit", req.model_dump())
        return SRResultResponse(**data)

    def explain(self, req: SRExplainRequest) -> RefinementResponse:
        data = _post(f"{self.base_url}/explain", req.model_dump())
        return RefinementResponse(**data)


# ── simpactx client ────────────────────────────────────────────────────────────

class SimpactxClient:
    """Thin client for the simpactx API service."""

    def __init__(self, base_url: str = _SIMPACTX_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def shap(self, req: SHAPRequest) -> SHAPResponse:
        data = _post(f"{self.base_url}/shap", req.model_dump())
        return SHAPResponse(**data)

    def prototypes(self, req: PrototypesRequest) -> list[PrototypeItem]:
        data = _post(f"{self.base_url}/prototypes", req.model_dump())
        return [PrototypeItem(**item) for item in data]

    def explain(self, req: LocalExplainRequest) -> LocalExplainResponse:
        data = _post(f"{self.base_url}/explain", req.model_dump())
        ef_data = data.get("ef")
        return LocalExplainResponse(
            explanation=data["explanation"],
            ef=EFResponse(**ef_data) if ef_data else None,
            critic_score=data["critic_score"],
            rounds_used=data["rounds_used"],
            converged=data["converged"],
            latency_s=data["latency_s"],
        )

    def compute_ef(self, req: EFRequest) -> EFResponse:
        data = _post(f"{self.base_url}/ef", req.model_dump())
        return EFResponse(**data)
