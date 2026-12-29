from __future__ import annotations

from fastapi import APIRouter, HTTPException

from oram_sa3_server.registry import registry
from oram_sa3_server.schemas import LoadModelRequest, LoadModelResponse, ModelsResponse

router = APIRouter()


@router.get("/models", response_model=ModelsResponse)
def list_models() -> ModelsResponse:
    return ModelsResponse(providers=registry.list_status())


@router.post("/models/load", response_model=LoadModelResponse)
def load_model(request: LoadModelRequest) -> LoadModelResponse:
    try:
        result = registry.load_model(request.provider, request.model, request.device)
        return LoadModelResponse(**result)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

