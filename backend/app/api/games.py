import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.services import games as game_store
from app.services.llm import InvalidModelError, LLMError, resolve_model
from app.services.rag_chain import open_game, stream_open_game

router = APIRouter()


class GameCreate(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    model: str | None = Field(default=None, max_length=160)


class JoinRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    display_name: str | None = Field(default=None, max_length=80)


class StartRequest(BaseModel):
    started_by: str | None = Field(default=None, max_length=128)
    stream: bool = False


def _game_or_404(game_id: str) -> dict:
    game = game_store.get_game(game_id)
    if game is None:
        raise HTTPException(404, f"Game '{game_id}' not found")
    return game


@router.get("/")
async def list_games():
    return {"games": game_store.list_games()}


@router.post("/")
async def create_game(payload: GameCreate):
    model = payload.model
    if model:
        try:
            model = await resolve_model(model)
        except LLMError as e:
            raise HTTPException(503 if not isinstance(e, InvalidModelError) else 400, str(e))
    else:
        try:
            model = await resolve_model(None)
        except LLMError:
            model = None
    return game_store.create_game(title=payload.title, model=model)


@router.get("/{game_id}")
async def get_game(game_id: str):
    game = game_store.get_game_with_messages(game_id)
    if game is None:
        raise HTTPException(404, f"Game '{game_id}' not found")
    return game


@router.get("/{game_id}/messages")
async def get_game_messages(game_id: str, after_seq: int = 0):
    _game_or_404(game_id)
    return {"messages": game_store.get_messages(game_id, after_seq=after_seq)}


@router.post("/{game_id}/start")
async def start_game(game_id: str, payload: StartRequest | None = None):
    existing = _game_or_404(game_id)
    try:
        game = game_store.start_game(
            game_id,
            started_by=payload.started_by if payload else None,
        )
    except game_store.GameNotFoundError as e:
        raise HTTPException(404, str(e))
    except game_store.GameStateError as e:
        raise HTTPException(409, str(e))
    transitioned = existing["status"] == "lobby" and game["status"] == "active"
    if payload and payload.stream:
        async def event_stream():
            if transitioned:
                async for event in stream_open_game(game_id, game.get("model")):
                    yield f"data: {json.dumps(event)}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'done', 'already_active': True, 'game_status': game['status']})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")
    if transitioned:
        try:
            await open_game(game_id, game.get("model"))
        except Exception:
            # The game still starts even if the opening narration cannot be generated.
            pass
        game = game_store.get_game(game_id) or game
    return game


@router.post("/{game_id}/join")
async def join_game(game_id: str, payload: JoinRequest):
    try:
        return game_store.join_game(game_id, payload.user_id, payload.display_name)
    except game_store.GameNotFoundError as e:
        raise HTTPException(404, str(e))
