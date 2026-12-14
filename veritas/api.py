from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from veritas.http_clients import SimpactxClient, SymexClient
from veritas.pipeline import model_fidelity, run_pipeline
from veritas.schemas import MFRequest, MFResponse, RunRequest, RunResponse

UI_DIR = Path(__file__).parent / "ui" / "static"

app = FastAPI(title="veritas", version="0.1.0")
app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

symex = SymexClient()
simpactx = SimpactxClient()


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(UI_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "veritas",
        "upstream": {
            "symex": "ok" if symex.health() else "unreachable",
            "simpactx": "ok" if simpactx.health() else "unreachable",
        },
    }


@app.post("/run", response_model=RunResponse)
def run(body: RunRequest) -> RunResponse:
    try:
        return run_pipeline(body, symex, simpactx)
    except RuntimeError as exc:
        # a call to symex or simpactx failed
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/mf", response_model=MFResponse)
def mf(body: MFRequest) -> MFResponse:
    return model_fidelity(body)