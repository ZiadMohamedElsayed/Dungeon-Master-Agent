from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import documents, chat, connections, games
from app.core.db import close_pool, init_db
from app.core.tracing import configure_tracing

tracing_enabled = configure_tracing()


@asynccontextmanager
async def lifespan(app):
    init_db()
    yield
    close_pool()


app = FastAPI(title="Dungeon Master", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)

app.include_router(documents.router, prefix="/documents", tags=["documents"])
app.include_router(chat.router, prefix="/chat", tags=["chat"])
app.include_router(connections.router, prefix="/connections", tags=["connections"])
app.include_router(games.router, prefix="/games", tags=["games"])


@app.get("/health")
def health():
    return {"status": "ok"}
