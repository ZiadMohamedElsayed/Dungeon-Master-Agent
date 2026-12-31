"""Turn execution with a mocked agent: shape, streaming, local tool."""

from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.services import rag_chain as rc


def _formatted():
    return {
        "query": "I attack the goblin",
        "lore_context": "Lore",
        "campaign_context": "Campaign",
        "recent_context": "Recent",
        "lore_docs": [],
        "campaign_docs": [],
        "recent_turns": [{"turn": 6, "content": "prev"}],
    }


class FakeGraph:
    def __init__(self, result=None, items=None):
        self.result = result or {
            "messages": [AIMessage(content="You strike true!")],
            "lore_docs": [],
            "campaign_docs": [],
            "recent_turns": [],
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


@pytest.mark.asyncio
async def test_play_turn_shape():
    graph = FakeGraph(result={
        "messages": [AIMessage(content="Mocked narration.")],
        "lore_docs": [],
        "campaign_docs": [],
        "recent_turns": _formatted()["recent_turns"],
    })
    with (
        patch.object(rc, "resolve_model", new=AsyncMock(return_value="gemini/test")),
        patch.object(rc, "_dm_graph", graph),
        patch.object(rc, "_get_turn_count", return_value=7),
        patch.object(rc, "_save_turn_to_campaign") as save,
    ):
        res = await rc.play_turn("i attack", evaluate=False, model="gemini/test")
    assert res["turn"] == 7
    assert res["answer"] == "Mocked narration."
    assert res["recent_turns"] == [6]
    assert set(res["sources"]) == {"lore", "campaign"}
    assert graph.calls[0][1] == {"query": "i attack"}
    assert graph.calls[0][2] == {"configurable": {"model": "gemini/test"}}
    save.assert_called_once_with("i attack", "Mocked narration.", 7)


@pytest.mark.asyncio
async def test_stream_turn_event_sequence(monkeypatch):
    meta = {"langgraph_node": "model"}
    graph = FakeGraph(items=[
        ("custom", {"type": "sources", "sources": {"lore": [], "campaign": []}, "recent_turns": [{"turn": 6}]}),
        ("messages", (AIMessageChunk(content="hello ", id="m1"), meta)),
        ("messages", (AIMessageChunk(content="world", id="m1"), meta)),
        ("messages", (AIMessage(content="hello world", id="m1"), meta)),
        ("messages", (AIMessage(content="ignored", id="other"), {"langgraph_node": "retrieve"})),
    ])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "_get_turn_count", lambda: 8)
    monkeypatch.setattr(rc, "_save_turn_to_campaign", lambda *a: None)

    events = [e async for e in rc.stream_turn("look around", model="gemini/test")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "sources"
    assert kinds[-1] == "done"
    assert [e["token"] for e in events if e["type"] == "token"] == ["hello ", "world"]
    assert events[-1]["answer"] == "hello world"
    assert events[-1]["turn"] == 8


@pytest.mark.asyncio
async def test_stream_turn_emits_dice_and_streams_final(monkeypatch):
    meta = {"langgraph_node": "model"}
    graph = FakeGraph(items=[
        ("custom", {"type": "sources", "sources": {"lore": [], "campaign": []}, "recent_turns": []}),
        ("messages", (ToolMessage(content="Rolled 1d20: [8] + (0) = 8", name="roll_dice", tool_call_id="c1"), meta)),
        ("messages", (AIMessageChunk(content="You strike ", id="m2"), meta)),
        ("messages", (AIMessageChunk(content="true!", id="m2"), meta)),
    ])
    monkeypatch.setattr(rc, "resolve_model", AsyncMock(return_value="gemini/test"))
    monkeypatch.setattr(rc, "_dm_graph", graph)
    monkeypatch.setattr(rc, "_get_turn_count", lambda: 9)
    monkeypatch.setattr(rc, "_save_turn_to_campaign", lambda *a: None)

    events = [e async for e in rc.stream_turn("attack", model="gemini/test")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "sources"
    assert kinds[1] == "dice"
    assert kinds[-1] == "done"
    assert events[1]["notation"] == "1d20"
    assert events[1]["result"] == "Rolled 1d20: [8] + (0) = 8"
    assert [e["token"] for e in events if e["type"] == "token"] == ["You strike ", "true!"]
    assert events[-1]["answer"] == "You strike true!"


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
    assert calls == [("gemini/test", [rc.roll_dice])]

    version[0] += 1
    rc._get_bound_model("gemini/test")
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_evaluation_error_surfaced_not_raised():
    async def boom(*a, **k):
        raise RuntimeError("judge down")

    fake_eval = type("M", (), {"evaluate_without_reference": staticmethod(boom)})()
    graph = FakeGraph(result={
        "messages": [AIMessage(content="ans")],
        "lore_docs": [],
        "campaign_docs": [],
        "recent_turns": [],
    })
    with (
        patch.object(rc, "resolve_model", new=AsyncMock(return_value="gemini/test")),
        patch.object(rc, "_dm_graph", graph),
        patch.object(rc, "_get_turn_count", return_value=1),
        patch.object(rc, "_save_turn_to_campaign"),
        patch.dict("sys.modules", {"app.services.evaluator": fake_eval}),
    ):
        res = await rc.play_turn("q", evaluate=True)
    assert "error" in res["evaluation"]
