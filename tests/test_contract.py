"""veritas keeps its own copy of the services' request and response models.
With symex and simpactx installed, this checks that the copies still match."""
import pytest

import veritas.schemas as ours

SYMEX = {
    "SRFitConfig": "SRFitConfig",
    "SRFitRequest": "FitRequest",
    "SRResultResponse": "SRResultResponse",
    "SRExplainRequest": "ExplainRequest",
    "RefinementResponse": "RefinementResponse",
}
SIMPACTX = [
    "SHAPRequest", "SHAPResponse", "PrototypesRequest", "PrototypeItem",
    "LocalExplainRequest", "EFRequest", "EFResponse", "LocalExplainResponse",
]


def fields(model) -> dict:
    schema = model.model_json_schema()
    return {"properties": schema["properties"], "required": schema.get("required", [])}


def test_symex_models_match():
    theirs = pytest.importorskip("symex.schemas")
    for our_name, their_name in SYMEX.items():
        assert fields(getattr(ours, our_name)) == fields(getattr(theirs, their_name)), our_name


def test_simpactx_models_match():
    theirs = pytest.importorskip("simpactx.schemas")
    for name in SIMPACTX:
        assert fields(getattr(ours, name)) == fields(getattr(theirs, name)), name