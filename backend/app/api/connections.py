from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.llm import connect_provider, connection_status, disconnect_provider

router = APIRouter()


class ConnectRequest(BaseModel):
    provider: str = Field(min_length=1, max_length=40)
    api_key: str = Field(default="", max_length=500)
    base_url: str | None = Field(default=None, max_length=500)


@router.get("/")
async def list_connections():
    return await connection_status()


@router.post("/")
async def connect(request: ConnectRequest):
    try:
        models = await connect_provider(
            request.provider,
            request.api_key,
            request.base_url or "",
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"provider": request.provider, "models": models}


@router.delete("/{provider_id}")
async def disconnect(provider_id: str):
    try:
        return await disconnect_provider(provider_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
