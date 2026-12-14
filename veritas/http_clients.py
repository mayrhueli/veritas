"""Clients for the symex and simpactx REST services."""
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
    SRFitRequest,
    SRResultResponse,
)

SYMEX_URL = os.environ.get("SYMEX_API_URL", "http://localhost:8000")
SIMPACTX_URL = os.environ.get("SIMPACTX_API_URL", "http://localhost:8001")
TIMEOUT = int(os.environ.get("API_TIMEOUT_SECONDS", "600"))
MAX_RETRIES = int(os.environ.get("API_MAX_RETRIES", "3"))


def _post(url: str, payload: dict):
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, json=payload, timeout=TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)
    raise RuntimeError(f"POST {url} failed after {MAX_RETRIES} attempts: {last_exc}")


class Client:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def health(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False


class SymexClient(Client):
    def __init__(self, base_url: str = SYMEX_URL) -> None:
        super().__init__(base_url)

    def fit(self, req: SRFitRequest) -> SRResultResponse:
        return SRResultResponse(**_post(f"{self.base_url}/fit", req.model_dump()))

    def explain(self, req: SRExplainRequest) -> RefinementResponse:
        return RefinementResponse(**_post(f"{self.base_url}/explain", req.model_dump()))


class SimpactxClient(Client):
    def __init__(self, base_url: str = SIMPACTX_URL) -> None:
        super().__init__(base_url)

    def shap(self, req: SHAPRequest) -> SHAPResponse:
        return SHAPResponse(**_post(f"{self.base_url}/shap", req.model_dump()))

    def prototypes(self, req: PrototypesRequest) -> list[PrototypeItem]:
        items = _post(f"{self.base_url}/prototypes", req.model_dump())
        return [PrototypeItem(**item) for item in items]

    def explain(self, req: LocalExplainRequest) -> LocalExplainResponse:
        return LocalExplainResponse(**_post(f"{self.base_url}/explain", req.model_dump()))

    def compute_ef(self, req: EFRequest) -> EFResponse:
        return EFResponse(**_post(f"{self.base_url}/ef", req.model_dump()))