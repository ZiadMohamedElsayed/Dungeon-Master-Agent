"""Game lifecycle, transcript, and summary storage in Postgres."""

from __future__ import annotations

import uuid

from psycopg.types.json import Jsonb

from app.core.db import get_pool


class GameError(Exception):
    """Base error for game operations."""


class GameNotFoundError(GameError):
    pass


class GameStateError(GameError):
    pass


def _next_seq(conn, game_id: str) -> int:
    # The caller already holds the games row lock, which serializes appends per game.
    row = conn.execute(
        "SELECT COALESCE(MAX(game_seq), 0) + 1 AS seq FROM messages WHERE game_id = %s",
        (game_id,),
    ).fetchone()
    return int(row["seq"])


def _lock_game(conn, game_id: str) -> dict:
    row = conn.execute(
        "SELECT * FROM games WHERE id = %s FOR UPDATE",
        (game_id,),
    ).fetchone()
    if row is None:
        raise GameNotFoundError(f"Game '{game_id}' not found.")
    return row


def create_game(title: str | None = None, model: str | None = None) -> dict:
    game_id = str(uuid.uuid4())
    clean_title = (title or "").strip() or "New Adventure"
    with get_pool().connection() as conn:
        row = conn.execute(
            """
            INSERT INTO games (id, title, model)
            VALUES (%s, %s, %s)
            RETURNING *
            """,
            (game_id, clean_title[:120], model),
        ).fetchone()
    return row


def list_games() -> list[dict]:
    with get_pool().connection() as conn:
        rows = conn.execute(
            """
            SELECT g.*,
                   (SELECT COUNT(*) FROM messages m WHERE m.game_id = g.id) AS message_count
            FROM games g
            ORDER BY g.created_at DESC
            """
        ).fetchall()
    return rows


def get_game(game_id: str) -> dict | None:
    with get_pool().connection() as conn:
        return conn.execute("SELECT * FROM games WHERE id = %s", (game_id,)).fetchone()


def get_game_with_messages(game_id: str, after_seq: int = 0) -> dict | None:
    game = get_game(game_id)
    if game is None:
        return None
    return {
        **game,
        "messages": get_messages(game_id, after_seq=after_seq),
        "players": list_players(game_id),
    }


def start_game(game_id: str, started_by: str | None = None) -> dict:
    with get_pool().connection() as conn:
        game = _lock_game(conn, game_id)
        if game["status"] == "ended":
            raise GameStateError("Cannot start an ended game.")
        if game["status"] == "lobby":
            game = conn.execute(
                """
                UPDATE games
                SET status = 'active', started_at = now(), started_by = %s
                WHERE id = %s
                RETURNING *
                """,
                (started_by or "user", game_id),
            ).fetchone()
        return game


def end_game(game_id: str, reason: str | None = None, ended_by: str = "agent") -> dict:
    with get_pool().connection() as conn:
        game = _lock_game(conn, game_id)
        if game["status"] == "ended":
            return game
        if game["status"] != "active":
            raise GameStateError("Only an active game can end.")
        return conn.execute(
            """
            UPDATE games
            SET status = 'ended', ended_at = now(), ended_by = %s, end_reason = %s
            WHERE id = %s
            RETURNING *
            """,
            (ended_by, reason, game_id),
        ).fetchone()


def list_players(game_id: str) -> list[dict]:
    with get_pool().connection() as conn:
        return conn.execute(
            "SELECT user_id, display_name, joined_at FROM game_players WHERE game_id = %s ORDER BY joined_at",
            (game_id,),
        ).fetchall()


def join_game(game_id: str, user_id: str, display_name: str | None = None) -> dict:
    with get_pool().connection() as conn:
        if conn.execute("SELECT 1 FROM games WHERE id = %s", (game_id,)).fetchone() is None:
            raise GameNotFoundError(f"Game '{game_id}' not found.")
        conn.execute(
            """
            INSERT INTO game_players (game_id, user_id, display_name)
            VALUES (%s, %s, %s)
            ON CONFLICT (game_id, user_id)
            DO UPDATE SET display_name = COALESCE(EXCLUDED.display_name, game_players.display_name)
            """,
            (game_id, user_id, display_name),
        )
        players = conn.execute(
            "SELECT user_id, display_name, joined_at FROM game_players WHERE game_id = %s ORDER BY joined_at",
            (game_id,),
        ).fetchall()
    return {"game_id": game_id, "players": players}


def delete_game(game_id: str) -> bool:
    with get_pool().connection() as conn:
        row = conn.execute("DELETE FROM games WHERE id = %s RETURNING id", (game_id,)).fetchone()
    return row is not None


def add_player_message(
    game_id: str,
    content: str,
    *,
    player_name: str | None = None,
    user_id: str | None = None,
) -> tuple[dict, int]:
    with get_pool().connection() as conn:
        game = _lock_game(conn, game_id)
        if game["status"] != "active":
            raise GameStateError("Game is not active.")
        turn = int(game["turn_count"]) + 1
        seq = _next_seq(conn, game_id)
        row = conn.execute(
            """
            INSERT INTO messages (game_id, game_seq, role, player_name, user_id, content, turn)
            VALUES (%s, %s, 'player', %s, %s, %s, %s)
            RETURNING *
            """,
            (game_id, seq, player_name, user_id, content, turn),
        ).fetchone()
        conn.execute(
            "UPDATE games SET turn_count = %s WHERE id = %s",
            (turn, game_id),
        )
    return row, turn


def save_dm_message(
    game_id: str,
    content: str,
    turn: int,
    *,
    sources: dict | None = None,
    dice: list | None = None,
    ended: bool = False,
    end_reason: str | None = None,
) -> dict:
    with get_pool().connection() as conn:
        game = _lock_game(conn, game_id)
        if game["status"] not in ("active", "ended"):
            raise GameStateError("Game is not active.")
        seq = _next_seq(conn, game_id)
        row = conn.execute(
            """
            INSERT INTO messages (game_id, game_seq, role, content, turn, sources, dice)
            VALUES (%s, %s, 'dm', %s, %s, %s, %s)
            RETURNING *
            """,
            (game_id, seq, content, turn, Jsonb(sources or {}), Jsonb(dice or [])),
        ).fetchone()
        conn.execute(
            "UPDATE games SET turn_count = GREATEST(turn_count, %s) WHERE id = %s",
            (turn, game_id),
        )
        if ended and game["status"] != "ended":
            conn.execute(
                """
                UPDATE games
                SET status = 'ended', ended_at = now(), ended_by = 'agent', end_reason = %s
                WHERE id = %s
                """,
                (end_reason, game_id),
            )
    return row


def delete_message(game_id: str, game_seq: int) -> None:
    with get_pool().connection() as conn:
        conn.execute(
            "DELETE FROM messages WHERE game_id = %s AND game_seq = %s AND role = 'player'",
            (game_id, game_seq),
        )


def get_messages(game_id: str, after_seq: int = 0) -> list[dict]:
    with get_pool().connection() as conn:
        rows = conn.execute(
            """
            SELECT game_seq, role, player_name, user_id, content, turn,
                   sources, dice, created_at
            FROM messages
            WHERE game_id = %s AND game_seq > %s
            ORDER BY game_seq
            """,
            (game_id, after_seq),
        ).fetchall()
    for row in rows:
        row["seq"] = row.pop("game_seq")
    return rows


def get_recent_turns(game_id: str, limit: int, before_turn: int | None = None) -> list[dict]:
    """Last N complete/partial turns verbatim, oldest-first."""
    if limit <= 0:
        return []
    with get_pool().connection() as conn:
        rows = conn.execute(
            """
            WITH recent AS (
                SELECT DISTINCT turn
                FROM messages
                WHERE game_id = %s
                  AND role IN ('player', 'dm')
                  AND turn IS NOT NULL
                  AND turn < COALESCE(%s::int, 2147483647)
                ORDER BY turn DESC
                LIMIT %s
            )
            SELECT m.turn, m.role, m.content
            FROM messages m
            JOIN recent r ON r.turn = m.turn
            WHERE m.game_id = %s AND m.role IN ('player', 'dm')
            ORDER BY m.game_seq
            """,
            (game_id, before_turn, limit, game_id),
        ).fetchall()
    grouped: dict[int, dict] = {}
    for row in rows:
        entry = grouped.setdefault(row["turn"], {"turn": row["turn"], "player": "", "dm": ""})
        if row["role"] == "player":
            entry["player"] = row["content"]
        else:
            entry["dm"] = row["content"]
    turns = []
    for turn in sorted(grouped):
        entry = grouped[turn]
        lines = [f"[Turn {turn}]"]
        if entry["player"]:
            lines.append(f"Player: {entry['player']}")
        if entry["dm"]:
            lines.append(f"DM: {entry['dm']}")
        turns.append({"turn": turn, "content": "\n".join(lines)})
    return turns


def get_messages_after_turn(game_id: str, after_turn: int) -> list[dict]:
    with get_pool().connection() as conn:
        return conn.execute(
            """
            SELECT turn, role, content, created_at
            FROM messages
            WHERE game_id = %s AND role IN ('player', 'dm')
              AND (COALESCE(turn, 0) > %s OR (COALESCE(turn, 0) = 0 AND %s = 0))
            ORDER BY game_seq
            """,
            (game_id, after_turn, after_turn),
        ).fetchall()


def latest_summary(game_id: str) -> dict | None:
    with get_pool().connection() as conn:
        return conn.execute(
            """
            SELECT * FROM game_summaries
            WHERE game_id = %s
            ORDER BY up_to_turn DESC, id DESC
            LIMIT 1
            """,
            (game_id,),
        ).fetchone()


def save_summary(game_id: str, up_to_turn: int, summary_text: str) -> dict:
    with get_pool().connection() as conn:
        return conn.execute(
            """
            INSERT INTO game_summaries (game_id, up_to_turn, summary_text)
            VALUES (%s, %s, %s)
            ON CONFLICT (game_id, up_to_turn)
            DO UPDATE SET summary_text = EXCLUDED.summary_text, created_at = now()
            RETURNING *
            """,
            (game_id, up_to_turn, summary_text),
        ).fetchone()
