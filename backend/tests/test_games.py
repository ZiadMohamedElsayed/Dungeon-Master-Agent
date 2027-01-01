"""Game lifecycle, persisted transcript, isolation, ordering, and summaries."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import app.api.chat as chat_api
import app.api.games as games_api
from app.main import app
from app.services import games as gs
from app.services import rag_chain as rc

client = TestClient(app)
pytestmark = pytest.mark.usefixtures("db")


def _create(title="Test Game", model="gemini/test"):
    return gs.create_game(title=title, model=model)


def test_game_lifecycle_and_transcript():
    game = _create()
    gid = game["id"]
    assert game["status"] == "lobby"

    with pytest.raises(gs.GameStateError):
        gs.add_player_message(gid, "hello")

    started = gs.start_game(gid, started_by="Ana")
    assert started["status"] == "active"
    assert started["started_by"] == "Ana"

    gs.join_game(gid, "u1", "Ana")
    gs.join_game(gid, "u2", "Bo")
    joined = gs.join_game(gid, "u1", "Ana Updated")
    assert len(joined["players"]) == 2

    player, turn = gs.add_player_message(gid, "I open the door", player_name="Ana", user_id="u1")
    assert turn == 1 and player["game_seq"] == 1
    dm = gs.save_dm_message(gid, "The door creaks open.", 1, sources={"lore": []}, dice=[])
    assert dm["game_seq"] == 2

    detail = gs.get_game_with_messages(gid)
    assert [m["seq"] for m in detail["messages"]] == [1, 2]
    assert [m["role"] for m in detail["messages"]] == ["player", "dm"]
    assert detail["messages"][0]["player_name"] == "Ana"
    assert detail["messages"][1]["content"] == "The door creaks open."
    assert detail["turn_count"] == 1
    assert gs.get_messages(gid, after_seq=1)[0]["seq"] == 2
    assert gs.get_messages(gid, after_seq=2) == []


def test_lobby_and_ended_reject_turns():
    game = _create()
    gid = game["id"]
    with pytest.raises(gs.GameStateError):
        gs.end_game(gid)

    gs.start_game(gid)
    gs.add_player_message(gid, "first")
    gs.save_dm_message(gid, "done", 1, ended=True, end_reason="Victory")

    ended = gs.get_game(gid)
    assert ended["status"] == "ended"
    assert ended["ended_by"] == "agent"
    assert ended["end_reason"] == "Victory"

    with pytest.raises(gs.GameStateError):
        gs.add_player_message(gid, "too late")
    with pytest.raises(gs.GameStateError):
        gs.start_game(gid)
    # idempotent explicit end
    assert gs.end_game(gid)["status"] == "ended"


def test_game_isolation_for_recent_turns_and_summaries():
    g1, g2 = _create("One")["id"], _create("Two")["id"]
    for gid, text in ((g1, "game one content"), (g2, "game two content")):
        gs.start_game(gid)
        gs.add_player_message(gid, text)
        gs.save_dm_message(gid, f"reply to {text}", 1)

    assert gs.get_recent_turns(g1, 10)[0]["content"].endswith("game one content")
    assert "game two" not in gs.get_recent_turns(g1, 10)[0]["content"]
    assert "game one" not in gs.get_recent_turns(g2, 10)[0]["content"]

    gs.save_summary(g1, 1, "summary one")
    gs.save_summary(g2, 1, "summary two")
    assert gs.latest_summary(g1)["summary_text"] == "summary one"
    assert gs.latest_summary(g2)["summary_text"] == "summary two"


def test_concurrent_turns_get_unique_order():
    gid = _create()["id"]
    gs.start_game(gid)

    def add(i):
        row, turn = gs.add_player_message(gid, f"action {i}", player_name=f"p{i}")
        return row["game_seq"], turn

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(add, range(6)))

    seqs = sorted(r[0] for r in results)
    turns = sorted(r[1] for r in results)
    assert seqs == [1, 2, 3, 4, 5, 6]
    assert turns == [1, 2, 3, 4, 5, 6]
    assert [m["seq"] for m in gs.get_messages(gid)] == [1, 2, 3, 4, 5, 6]


@pytest.mark.asyncio
async def test_maybe_summarize_threshold_and_incremental(monkeypatch):
    gid = _create()["id"]
    gs.start_game(gid)
    gs.add_player_message(gid, "short")
    gs.save_dm_message(gid, "reply", 1)

    seen = []

    class FakeSummarizer:
        async def ainvoke(self, messages):
            seen.append(messages[-1].content)
            return AIMessage(content="Rolling summary.")

    monkeypatch.setattr(rc, "get_chat_model", lambda model, **kw: FakeSummarizer())
    monkeypatch.setattr(rc.settings, "summary_max_chars", 500)

    monkeypatch.setattr(rc.settings, "summary_trigger_chars", 10000)
    assert await rc.maybe_summarize(gid, "gemini/test") is None
    assert seen == []

    monkeypatch.setattr(rc.settings, "summary_trigger_chars", 5)
    first = await rc.maybe_summarize(gid, "gemini/test")
    assert first["up_to_turn"] == 1
    assert first["summary_text"] == "Rolling summary."
    assert "short" in seen[0]

    # no new turns → no extra LLM call
    assert await rc.maybe_summarize(gid, "gemini/test") is None
    assert len(seen) == 1

    # new turn folds into previous summary
    gs.add_player_message(gid, "new action")
    gs.save_dm_message(gid, "new reply", 2)
    second = await rc.maybe_summarize(gid, "gemini/test")
    assert second["up_to_turn"] == 2
    assert "Rolling summary." in seen[1]
    assert "new action" in seen[1]


@pytest.mark.asyncio
async def test_open_game_persists_opening_narration(monkeypatch):
    game = _create("Opening Test")
    gid = game["id"]
    gs.start_game(gid)

    class FakeOpeningGraph:
        def __init__(self):
            self.payload = None

        async def ainvoke(self, payload, config=None):
            self.payload = payload
            return {
                "messages": [AIMessage(content="You wake in the village square as bells ring.")],
                "sources": {"lore": [{"source": "lore.txt", "snippet": "village"}], "summary": None, "recent": []},
            }

    graph = FakeOpeningGraph()
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))

    row = await rc.open_game(gid, "gemini/test")
    assert row is not None and row["content"].startswith("You wake")
    assert graph.payload["opening"] is True
    assert graph.payload["title"] == "Opening Test"
    assert graph.payload["game_id"] == gid
    assert graph.payload["query"].startswith("Opening Test")

    detail = gs.get_game_with_messages(gid)
    assert len(detail["messages"]) == 1
    msg = detail["messages"][0]
    assert msg["role"] == "dm" and msg["turn"] == 0
    assert msg["content"] == "You wake in the village square as bells ring."
    assert detail["turn_count"] == 0

    # Opening narration is visible to short-term memory and first summary fold.
    recent = gs.get_recent_turns(gid, 5)
    assert recent and "You wake" in recent[0]["content"]
    assert "Player:" not in recent[0]["content"]
    assert any("You wake" in r["content"] for r in gs.get_messages_after_turn(gid, 0))
    assert gs.get_messages_after_turn(gid, 1) == []


@pytest.mark.asyncio
async def test_start_stream_emits_opening_progress_events(monkeypatch):
    gid = _create("Stream Start")["id"]

    async def fake_stream(game_id, model=None):
        assert game_id == gid
        yield {"type": "status", "stage": "retrieving_lore", "label": "Consulting the world lore..."}
        yield {"type": "sources", "sources": {"lore": [], "summary": None, "recent": []}}
        yield {"type": "status", "stage": "weaving_opening", "label": "Weaving the opening scene..."}
        yield {"type": "token", "token": "Welcome"}
        yield {
            "type": "done", "turn": 0, "answer": "Welcome",
            "sources": {}, "dice": [], "dm_seq": 1, "game_status": "active",
        }

    monkeypatch.setattr(games_api, "stream_open_game", fake_stream)
    r = client.post(f"/games/{gid}/start", json={"started_by": "Ana", "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[5:].strip())
        for line in r.text.splitlines()
        if line.startswith("data:")
    ]
    assert [e["type"] for e in events] == ["status", "sources", "status", "token", "done"]
    assert events[0]["stage"] == "retrieving_lore"
    assert events[2]["stage"] == "weaving_opening"
    assert gs.get_game(gid)["status"] == "active"


@pytest.mark.asyncio
async def test_start_survives_opening_failure(monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("LLM down")

    monkeypatch.setattr(games_api, "open_game", boom)
    gid = _create("No Opening")["id"]
    detail = client.post(f"/games/{gid}/start")
    assert detail.status_code == 200
    assert detail.json()["status"] == "active"
    assert gs.get_game(gid)["status"] == "active"


@pytest.mark.asyncio
async def test_games_api_lifecycle_and_chat_guards(monkeypatch):
    opening = AsyncMock(return_value=None)
    monkeypatch.setattr(games_api, "open_game", opening)
    created = client.post("/games/", json={"title": "API Game", "model": "gemini/test"})
    assert created.status_code == 200
    game = created.json()
    gid = game["id"]
    assert game["status"] == "lobby"

    listing = client.get("/games/").json()["games"]
    assert any(g["id"] == gid for g in listing)

    detail = client.get(f"/games/{gid}")
    assert detail.status_code == 200
    assert detail.json()["messages"] == []

    blocked = client.post("/chat/", json={"game_id": gid, "query": "hello", "model": "gemini/test"})
    assert blocked.status_code == 409

    joined = client.post(f"/games/{gid}/join", json={"user_id": "u1", "display_name": "Ana"})
    assert joined.status_code == 200
    assert joined.json()["players"][0]["display_name"] == "Ana"

    started = client.post(f"/games/{gid}/start", json={"started_by": "Ana"})
    assert started.status_code == 200
    assert started.json()["status"] == "active"
    opening.assert_awaited_once_with(gid, "gemini/test")

    # Starting an already-active game must not regenerate the opening.
    assert client.post(f"/games/{gid}/start", json={"started_by": "Ana"}).status_code == 200
    assert opening.await_count == 1

    fake_turn = AsyncMock(return_value={
        "turn": 1,
        "answer": "Hi",
        "sources": {"lore": [], "summary": None, "recent": []},
        "dice": [],
        "ended": False,
        "end_reason": None,
        "game_status": "active",
        "player_seq": 1,
        "dm_seq": 2,
    })
    monkeypatch.setattr(chat_api, "play_turn", fake_turn)
    r = client.post("/chat/", json={
        "game_id": gid,
        "query": "hello",
        "model": "gemini/test",
        "player_name": "Ana",
        "user_id": "u1",
    })
    assert r.status_code == 200
    assert r.json()["answer"] == "Hi"
    assert fake_turn.call_args.kwargs["game_id"] == gid

    assert client.get("/games/does-not-exist").status_code == 404
    assert client.post("/chat/", json={"game_id": "nope", "query": "hi"}).status_code == 404
