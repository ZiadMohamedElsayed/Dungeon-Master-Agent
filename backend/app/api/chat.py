from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from app.services.rag_chain import play_turn, stream_turn, cache_stats
from app.services import games as game_store
from app.services.llm import InvalidModelError, LLMError, resolve_model
import json

router = APIRouter()


class ChatRequest(BaseModel):
    game_id: str = Field(min_length=1, max_length=64)
    query: str = Field(min_length=1, max_length=4000)
    evaluate: bool = False
    reference: str | None = None
    stream: bool = False
    model: str | None = Field(default=None, max_length=160)
    player_name: str | None = Field(default=None, max_length=80)
    user_id: str | None = Field(default=None, max_length=128)


def _active_game(game_id: str) -> dict:
    game = game_store.get_game(game_id)
    if game is None:
        raise HTTPException(404, f"Game '{game_id}' not found")
    if game["status"] != "active":
        raise HTTPException(409, f"Game is {game['status']}; start it before playing.")
    return game


@router.post("/")
async def chat(request: ChatRequest):
    game = _active_game(request.game_id)
    model = request.model or game.get("model")
    try:
        model = await resolve_model(model)
    except LLMError as e:
        raise HTTPException(503 if not isinstance(e, InvalidModelError) else 400, str(e))

    if request.stream:
        async def gen():
            async for event in stream_turn(
                request.game_id,
                request.query,
                model=model,
                player_name=request.player_name,
                user_id=request.user_id,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    try:
        return await play_turn(
            game_id=request.game_id,
            query=request.query,
            evaluate=request.evaluate,
            reference=request.reference,
            model=model,
            player_name=request.player_name,
            user_id=request.user_id,
        )
    except game_store.GameStateError as e:
        raise HTTPException(409, str(e))
    except Exception as e:
        raise HTTPException(502, f"DM backend unavailable ({type(e).__name__}: {str(e)[:200]})")


@router.get("/cache/stats")
async def cache_statistics():
    return cache_stats()
