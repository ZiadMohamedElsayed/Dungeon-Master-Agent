"""Turn execution with a mocked agent: shape, streaming, local tools, endgame."""

from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.services import rag_chain as rc


def _sources():
    return {"lore": [], "summary": None, "recent": [{"turn": 6, "snippet": "prev"}]}


class FakeGraph:
    def __init__(self, result=None, items=None):
        self.result = result or {
            "messages": [AIMessage(content="You strike true!")],
            "lore_docs": [],
            "campaign_docs": [],
            "recent_turns": [{"turn": 6, "content": "prev"}],
            "sources": _sources(),
        }
        self.items = items or []
        self.calls = []

    async def ainvoke(self, payload, config=None):
        self.calls.append(("ainvoke", payload, config))
        return self.result

    async def astream(self, payload, config=None, stream_mode=None):
        self.calls.append(("astream", payload, config, stream_mode))
        for mode, data in self.items:
            yield mode, data


def _patch_persistence(monkeypatch=None):
    """Patch the Postgres-backed game store used by rag_chain."""
    saved = {}
    calls = {}

    def add_player_message(game_id, content, **kw):
        calls["add"] = (game_id, content, kw)
        return {"game_seq": 1}, 7

    def save_dm_message(game_id, content, turn, **kw):
        calls["save"] = (game_id, content, turn, kw)
        saved.update(kw)
        return {"game_seq": 2}

    def delete_message(game_id, seq):
        calls["delete"] = (game_id, seq)

    return {
        "add_player_message": add_player_message,
        "save_dm_message": save_dm_message,
        "delete_message": delete_message,
        "calls": calls,
        "saved": saved,
    }


@pytest.mark.asyncio
async def test_play_turn_shape(monkeypatch):
    graph = FakeGraph()
    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "maybe_summarize", AsyncMock(return_value=None))

    res = await rc.play_turn("g1", "i attack", evaluate=False, model="gemini/test", player_name="Ana")

    assert res["turn"] == 7
    assert res["answer"] == "You strike true!"
    assert res["recent_turns"] == [6]
    assert set(res["sources"]) == {"lore", "summary", "recent"}
    assert res["player_seq"] == 1 and res["dm_seq"] == 2
    assert graph.calls[0][1] == {"query": "i attack", "game_id": "g1"}
    assert graph.calls[0][2] == {"configurable": {"model": "gemini/test"}}
    assert store["calls"]["add"] == ("g1", "i attack", {"player_name": "Ana", "user_id": None})
    assert store["calls"]["save"][0] == "g1"
    assert store["calls"]["save"][1] == "You strike true!"
    assert store["calls"]["save"][2] == 7
    assert store["saved"]["ended"] is False


@pytest.mark.asyncio
async def test_play_turn_deletes_player_message_on_failure(monkeypatch):
    class BoomGraph(FakeGraph):
        async def ainvoke(self, payload, config=None):
            raise RuntimeError("boom")

    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", BoomGraph())
    monkeypatch.setattr(rc, "maybe_summarize", AsyncMock(return_value=None))

    with pytest.raises(RuntimeError):
        await rc.play_turn("g1", "q", model="gemini/test")
    assert store["calls"]["delete"] == ("g1", 1)


@pytest.mark.asyncio
async def test_stream_turn_event_sequence(monkeypatch):
    meta = {"langgraph_node": "model"}
    graph = FakeGraph(items=[
        ("custom", {"type": "sources", "sources": _sources(), "recent_turns": [{"turn": 6}]}),
        ("messages", (AIMessageChunk(content="hello ", id="m1"), meta)),
        ("messages", (AIMessageChunk(content="world", id="m1"), meta)),
        ("messages", (AIMessage(content="hello world", id="m1"), meta)),
        ("messages", (AIMessage(content="ignored", id="other"), {"langgraph_node": "retrieve"})),
    ])
    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "maybe_summarize", AsyncMock(return_value=None))

    events = [e async for e in rc.stream_turn("g1", "look around", model="gemini/test")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "sources"
    assert kinds[-1] == "done"
    assert [e["token"] for e in events if e["type"] == "token"] == ["hello ", "world"]
    assert events[-1]["answer"] == "hello world"
    assert events[-1]["turn"] == 7
    assert events[-1]["ended"] is False
    assert store["calls"]["save"][1] == "hello world"


@pytest.mark.asyncio
async def test_stream_turn_emits_dice_and_streams_final(monkeypatch):
    meta = {"langgraph_node": "model"}
    graph = FakeGraph(items=[
        ("custom", {"type": "sources", "sources": _sources(), "recent_turns": []}),
        ("messages", (ToolMessage(content="Rolled 1d20: [8] + (0) = 8", name="roll_dice", tool_call_id="c1"), meta)),
        ("messages", (AIMessageChunk(content="You strike ", id="m2"), meta)),
        ("messages", (AIMessageChunk(content="true!", id="m2"), meta)),
    ])
    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "maybe_summarize", AsyncMock(return_value=None))

    events = [e async for e in rc.stream_turn("g1", "attack", model="gemini/test")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "sources"
    assert kinds[1] == "dice"
    assert kinds[-1] == "done"
    assert events[1]["notation"] == "1d20"
    assert events[1]["result"] == "Rolled 1d20: [8] + (0) = 8"
    assert [e["token"] for e in events if e["type"] == "token"] == ["You strike ", "true!"]
    assert events[-1]["answer"] == "You strike true!"
    assert events[-1]["dice"] == [{"notation": "1d20", "result": "Rolled 1d20: [8] + (0) = 8"}]


@pytest.mark.asyncio
async def test_end_game_tool_ends_turn_and_stream(monkeypatch):
    end_msg = ToolMessage(content="Game ended: Dragon slain", name="end_game", tool_call_id="c9")
    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "maybe_summarize", AsyncMock(return_value=None))

    graph = FakeGraph(result={
        "messages": [
            AIMessage(content="The dragon falls. The realm is safe."),
            end_msg,
        ],
        "lore_docs": [],
        "campaign_docs": [],
        "recent_turns": [],
        "sources": _sources(),
    })
    monkeypatch.setattr(rc, "_dm_graph", graph)
    res = await rc.play_turn("g1", "finish it", model="gemini/test")
    assert res["ended"] is True
    assert res["end_reason"] == "Dragon slain"
    assert res["game_status"] == "ended"
    assert res["answer"] == "The dragon falls. The realm is safe."
    assert store["saved"]["ended"] is True
    assert store["saved"]["end_reason"] == "Dragon slain"

    meta = {"langgraph_node": "model"}
    stream_graph = FakeGraph(items=[
        ("custom", {"type": "sources", "sources": _sources(), "recent_turns": []}),
        ("messages", (AIMessageChunk(content="The end.", id="m3"), meta)),
        ("messages", (end_msg, meta)),
    ])
    monkeypatch.setattr(rc, "_dm_graph", stream_graph)
    events = [e async for e in rc.stream_turn("g1", "finish", model="gemini/test")]
    assert any(e["type"] == "ended" and e["reason"] == "Dragon slain" for e in events)
    assert events[-1]["ended"] is True
    assert events[-1]["game_status"] == "ended"


@pytest.mark.asyncio
async def test_stream_turn_forwards_progress_status_events(monkeypatch):
    meta = {"langgraph_node": "model"}
    statuses = [
        {"type": "status", "stage": "retrieving_lore", "label": "Consulting the world lore..."},
        {"type": "status", "stage": "thinking", "label": "The Dungeon Master is thinking..."},
        {"type": "status", "stage": "rolling_dice", "label": "Rolling the dice..."},
        {"type": "status", "stage": "narrating_outcome", "label": "Narrating the outcome..."},
    ]
    graph = FakeGraph(items=[
        ("custom", statuses[0]),
        ("custom", statuses[1]),
        ("custom", statuses[2]),
        ("custom", statuses[3]),
        ("messages", (AIMessageChunk(content="A hit!", id="m1"), meta)),
    ])
    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)

    events = [e async for e in rc.stream_turn("g1", "attack", model="gemini/test")]
    got = [(e["stage"], e["label"]) for e in events if e["type"] == "status"]
    assert got == [(s["stage"], s["label"]) for s in statuses]
    assert events[-1]["type"] == "done"


@pytest.mark.asyncio
async def test_stream_open_game_emits_progress_and_persists(monkeypatch):
    meta = {"langgraph_node": "model"}
    graph = FakeGraph(items=[
        ("custom", {"type": "status", "stage": "retrieving_lore", "label": "Consulting the world lore..."}),
        ("custom", {"type": "sources", "sources": _sources(), "recent_turns": []}),
        ("custom", {"type": "status", "stage": "weaving_opening", "label": "Weaving the opening scene..."}),
        ("messages", (AIMessageChunk(content="Welcome ", id="m1"), meta)),
        ("messages", (AIMessageChunk(content="travelers.", id="m1"), meta)),
        ("messages", (AIMessage(content="Welcome travelers.", id="m1"), meta)),
    ])
    store = _patch_persistence()
    monkeypatch.setattr(rc.game_store, "get_game", lambda gid: {"id": gid, "title": "Test", "model": "gemini/test"})
    monkeypatch.setattr(rc.game_store, "save_dm_message", store["save_dm_message"])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)

    events = [e async for e in rc.stream_open_game("g1", "gemini/test")]
    kinds = [e["type"] for e in events]
    assert kinds == ["status", "sources", "status", "token", "token", "done"]
    assert events[0]["stage"] == "retrieving_lore"
    assert events[2]["stage"] == "weaving_opening"
    assert events[-1]["turn"] == 0 and events[-1]["answer"] == "Welcome travelers."
    assert store["calls"]["save"][1] == "Welcome travelers."
    assert store["calls"]["save"][2] == 0
    assert graph.calls[0][1]["opening"] is True
    assert graph.calls[0][1]["title"] == "Test"


@pytest.mark.asyncio
async def test_stream_turn_deletes_player_message_on_error(monkeypatch):
    graph = FakeGraph(items=[
        ("custom", {"type": "sources", "sources": _sources(), "recent_turns": []}),
    ])
    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "maybe_summarize", AsyncMock(return_value=None))

    events = [e async for e in rc.stream_turn("g1", "q", model="gemini/test")]
    assert events[-1]["type"] == "error"
    assert store["calls"]["delete"] == ("g1", 1)


def test_graph_routing_for_tools_and_endgame():
    from langgraph.graph import END

    ai_plain = AIMessage(content="done")
    ai_tool = AIMessage(content="", tool_calls=[{"name": "end_game", "args": {"reason": "x"}, "id": "1"}])
    roll_msg = ToolMessage(content="Rolled 1d20: [8] + (0) = 8", name="roll_dice", tool_call_id="1")
    end_msg = ToolMessage(content="Game ended: x", name="end_game", tool_call_id="2")

    assert rc._route_after_model({"messages": [ai_plain]}) == END
    assert rc._route_after_model({"messages": [ai_tool]}) == "tools"
    assert rc._route_after_tools({"messages": [roll_msg]}) == "model"
    assert rc._route_after_tools({"messages": [end_msg]}) == END


def test_bound_model_cached_and_invalidated(monkeypatch):
    calls = []
    version = [1]

    class FakeModel:
        def __init__(self, model):
            self.model = model

        def bind_tools(self, tools):
            calls.append((self.model, tools))
            return ("bound", self.model)

    monkeypatch.setattr(rc, "_BOUND_MODELS", {})
    monkeypatch.setattr(rc, "_BOUND_MODEL_VERSION", -1)
    monkeypatch.setattr(rc, "connection_version", lambda: version[0])
    monkeypatch.setattr(rc, "get_chat_model", lambda model, **kw: FakeModel(model))

    assert rc._get_bound_model("gemini/test") == ("bound", "gemini/test")
    assert rc._get_bound_model("gemini/test") == ("bound", "gemini/test")
    assert calls == [("gemini/test", [rc.roll_dice, rc.end_game])]

    version[0] += 1
    rc._get_bound_model("gemini/test")
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_evaluation_error_surfaced_not_raised(monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("judge down")

    fake_eval = type("M", (), {"evaluate_without_reference": staticmethod(boom)})()
    graph = FakeGraph(result={
        "messages": [AIMessage(content="ans")],
        "lore_docs": [],
        "campaign_docs": [],
        "recent_turns": [],
        "sources": _sources(),
    })
    store = _patch_persistence()
    for name in ("add_player_message", "save_dm_message", "delete_message"):
        monkeypatch.setattr(rc.game_store, name, store[name])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "maybe_summarize", AsyncMock(return_value=None))
    monkeypatch.setitem(__import__("sys").modules, "app.services.evaluator", fake_eval)

    res = await rc.play_turn("g1", "q", evaluate=True, model="gemini/test")
    assert "error" in res["evaluation"]
