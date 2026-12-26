from __future__ import annotations

from fastapi import APIRouter, Request

from oram_sa3_server.routes._utils import run_audio_edit
from oram_sa3_server.schemas import GenerationResult

router = APIRouter()


@router.post("/continue", response_model=GenerationResult)
async def continue_audio(request: Request) -> GenerationResult:
    return await run_audio_edit(request, "continuation")
