"""Postgres connection pool and schema bootstrap for games."""

from __future__ import annotations

import os
import threading

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

import app.core.config  # noqa: F401  (ensures .env is loaded before reading env)

_pool: ConnectionPool | None = None
_pool_lock = threading.Lock()


def database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    return url


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ConnectionPool(
                    conninfo=database_url(),
                    min_size=1,
                    max_size=10,
                    open=True,
                    kwargs={"row_factory": dict_row},
                )
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS games (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'lobby'
            CHECK (status IN ('lobby', 'active', 'ended')),
        model TEXT,
        turn_count INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        started_at TIMESTAMPTZ,
        ended_at TIMESTAMPTZ,
        started_by TEXT,
        ended_by TEXT,
        end_reason TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id BIGSERIAL PRIMARY KEY,
        game_id TEXT NOT NULL REFERENCES games(id) ON DELETE CASCADE,
        game_seq INTEGER NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('player', 'dm', 'system')),
        player_name TEXT,
        user_id TEXT,
        content TEXT NOT NULL,
        turn INTEGER,
        sources JSONB NOT NULL DEFAULT '{}'::jsonb,
        dice JSONB NOT NULL DEFAULT '[]'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (game_id, game_seq)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_messages_game_seq
    ON messages (game_id, game_seq)
    """,
    """
    CREATE TABLE IF NOT EXISTS game_summaries (
        id BIGSERIAL PRIMARY KEY,
        game_id TEXT NOT NULL REFERENCES games(id) ON DELETE CASCADE,
        up_to_turn INTEGER NOT NULL,
        summary_text TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (game_id, up_to_turn)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS game_players (
        game_id TEXT NOT NULL REFERENCES games(id) ON DELETE CASCADE,
        user_id TEXT NOT NULL,
        display_name TEXT,
        joined_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (game_id, user_id)
    )
    """,
)


def init_db() -> None:
    with get_pool().connection() as conn:
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)
