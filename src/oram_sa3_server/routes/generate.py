from __future__ import annotations

from fastapi import APIRouter, HTTPException

from oram_sa3_server.routes._utils import run_provider_method, validate_loras
from oram_sa3_server.schemas import GenerateRequest, GenerationResult

router = APIRouter()


@router.post("/generate", response_model=GenerationResult)
def generate(request: GenerateRequest) -> GenerationResult:
    try:
        validate_loras(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return run_provider_method(request, "text-to-audio", "generate")

