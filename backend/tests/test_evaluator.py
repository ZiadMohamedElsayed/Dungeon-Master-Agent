"""Evaluator: parsing, judge caching, total-failure signal."""

from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from app.services import evaluator as ev


class FakeJudgeModel(Runnable):
    def __init__(self, reply="4"):
        self.reply = reply
        self.calls = 0

    def _reply(self, prompt_value):
        self.calls += 1
        messages = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
        assert "Reply with ONLY the integer score" in messages[0].content
        return AIMessage(content=self.reply)

    def invoke(self, input, config=None, **kwargs):
        return self._reply(input)

    async def ainvoke(self, input, config=None, **kwargs):
        return self._reply(input)


def _patched_judge(llm):
    return (
        patch.object(ev, "resolve_model", new=AsyncMock(return_value="gemini/test")),
        patch.object(ev, "get_chat_model", return_value=llm),
    )


@pytest.fixture
def docs():
    return [Document(page_content="Mira tends the bar.", metadata={})]


def test_parse_score():
    assert ev._parse_score("Score: 5") == 5
    assert ev._parse_score("4") == 4
    assert ev._parse_score("no digits here") is None
    assert ev._parse_score("") is None


def test_cache_key_stable_and_sensitive(docs):
    ctx = ev._build_contexts(docs, [])
    k1 = ev._judge_cache_key("q", "a", ctx, None, ["dm_relevance"])
    assert k1 == ev._judge_cache_key("q", "a", ctx, None, ["dm_relevance"])
    assert k1 != ev._judge_cache_key("q!", "a", ctx, None, ["dm_relevance"])


@pytest.mark.asyncio
async def test_second_identical_eval_makes_zero_calls(docs):
    llm = FakeJudgeModel()
    p1, p2 = _patched_judge(llm)
    with p1, p2:
        ev._JUDGE_CACHE.clear()
        r1 = await ev.evaluate_without_reference("q?", "a!", docs, [])
        assert llm.calls == 3
        r2 = await ev.evaluate_without_reference("q?", "a!", docs, [])
        assert llm.calls == 3
    assert r1 == r2 == {
        "dm_relevance": 4,
        "lore_consistency": 4,
        "narrative_quality": 4,
    }


@pytest.mark.asyncio
async def test_reference_adds_two_metrics(docs):
    llm = FakeJudgeModel("5")
    p1, p2 = _patched_judge(llm)
    with p1, p2:
        ev._JUDGE_CACHE.clear()
        res = await ev.evaluate_with_reference("q", "a", docs, [], "ref")
    assert set(res) == {
        "dm_relevance",
        "lore_consistency",
        "narrative_quality",
        "context_precision",
        "context_recall",
    }
    assert all(v == 5 for v in res.values())


@pytest.mark.asyncio
async def test_total_failure_raises(docs):
    p1, p2 = _patched_judge(FakeJudgeModel("garbage no score"))
    with p1, p2:
        ev._JUDGE_CACHE.clear()
        with pytest.raises(RuntimeError):
            await ev.evaluate_without_reference("q", "a", docs, [])
