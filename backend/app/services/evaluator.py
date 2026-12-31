"""DM response evaluation via direct Gemini-judge calls (1-5 rubrics).

Replaces RAGAS (0.3.1 and even 0.4.3 hard-import
`langchain_community.chat_models.vertexai`, removed in
langchain-community 0.4.x — unfixable without shims).

Each metric is one async LLM call running a fixed 1-5 rubric over the
turn's query/answer/retrieved contexts (+ reference when provided).
`evaluate_turn` is @traceable so evaluations show up in LangSmith.
"""

import asyncio
import hashlib
import json
import re
from collections import OrderedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import settings
from app.services.llm import get_chat_model, resolve_model

_JUDGE_PROMPT = ChatPromptTemplate.from_messages([("human", "{prompt}")])

try:
    from langsmith import traceable
except ImportError:  # langsmith not installed (e.g. old docker image)

    def traceable(*dargs, **dkwargs):
        def wrap(fn):
            return fn

        if dargs and callable(dargs[0]) and len(dargs) == 1 and not dkwargs:
            return dargs[0]
        return wrap


# ── Rubrics (name → score descriptions) ──────────────────────────────────────

RUBRICS: dict[str, dict[str, str]] = {
    "dm_relevance": {
        "1": "The response completely ignores the player's action or contradicts it.",
        "2": "The response barely acknowledges the player's action with little narrative build.",
        "3": "The response addresses the action but the narrative connection is weak or generic.",
        "4": "The response directly addresses the action with good narrative coherence.",
        "5": "The response masterfully builds upon the action in a rich, narratively compelling way.",
    },
    "lore_consistency": {
        "1": "The response directly contradicts multiple established lore or campaign facts.",
        "2": "The response contradicts at least one established fact.",
        "3": "The response is mostly consistent but introduces ambiguous or uncertain details.",
        "4": "The response is consistent with all retrieved lore and campaign history.",
        "5": "The response is perfectly consistent and enriches the established lore naturally.",
    },
    "narrative_quality": {
        "1": "The response is flat, has no sensory detail, and ends with no decision point.",
        "2": "The response has minimal immersion and a weak or missing decision point.",
        "3": "The response is moderately immersive with a clear but uninspired decision point.",
        "4": "The response is vivid and engaging with a clear, meaningful decision point.",
        "5": "The response is exceptionally immersive, uses rich sensory detail, and ends with a compelling, dramatically tense decision point.",
    },
    "context_precision": {
        "1": "None of the retrieved context is relevant to the reference answer.",
        "2": "Only a small fraction of the retrieved context is relevant.",
        "3": "About half of the retrieved context is relevant.",
        "4": "Most of the retrieved context is relevant.",
        "5": "All retrieved context is relevant to the reference answer.",
    },
    "context_recall": {
        "1": "The response covers none of the reference answer's key points.",
        "2": "The response covers only a small fraction of the reference's key points.",
        "3": "The response covers about half of the reference's key points.",
        "4": "The response covers most of the reference's key points.",
        "5": "The response covers all of the reference answer's key points.",
    },
}

BASE_METRICS = ["dm_relevance", "lore_consistency", "narrative_quality"]
REFERENCE_METRICS = ["context_precision", "context_recall"]

_MAX_CONTEXT_CHARS = 4000
_MAX_ANSWER_CHARS = 3000

# Judge-score cache: identical (query, answer, contexts, reference) replays
# (retries, double-submits) skip 3-5 Gemini calls. Judging is meant to be
# deterministic, so entries never go stale; LRU-bounded.
_JUDGE_CACHE: OrderedDict = OrderedDict()


def _judge_cache_key(
    query: str, answer: str, contexts: str, reference: str | None, metrics: list
) -> str:
    blob = json.dumps(
        {"q": query, "a": answer, "c": contexts, "r": reference, "m": metrics},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _build_contexts(lore_docs: list, campaign_docs: list) -> str:
    texts = [d.page_content for d in (lore_docs or []) + (campaign_docs or [])]
    joined = "\n\n---\n\n".join(texts)
    if len(joined) > _MAX_CONTEXT_CHARS:
        joined = joined[:_MAX_CONTEXT_CHARS] + "… [truncated]"
    return joined or "[no retrieved context]"


def _judge_prompt(
    metric: str, query: str, answer: str, contexts: str, reference: str | None
) -> str:
    rubric_lines = "\n".join(
        f"{score}: {desc}" for score, desc in RUBRICS[metric].items()
    )
    ref_block = f"\nReference answer:\n{reference}\n" if reference else ""
    return (
        f"You are a strict judge of AI Dungeon Master narration. "
        f"Score the DM response on '{metric}' with exactly one integer 1-5.\n\n"
        f"Rubric:\n{rubric_lines}\n\n"
        f"Player action:\n{query}\n\n"
        f"DM response:\n{answer[:_MAX_ANSWER_CHARS]}\n\n"
        f"Retrieved context:\n{contexts}\n"
        f"{ref_block}\n"
        f"Reply with ONLY the integer score (1, 2, 3, 4, or 5), nothing else."
    )


def _parse_score(text: str) -> int | None:
    match = re.search(r"\b([1-5])\b", text or "")
    return int(match.group(1)) if match else None


def _build_judge_chain(model: str):
    return _JUDGE_PROMPT | get_chat_model(model, temperature=0) | StrOutputParser()


async def _score_metric(
    judge_chain,
    metric: str,
    query: str,
    answer: str,
    contexts: str,
    reference: str | None,
) -> tuple[str, int | None]:
    prompt_text = _judge_prompt(metric, query, answer, contexts, reference)
    for attempt in range(2):
        try:
            reply = await judge_chain.ainvoke({"prompt": prompt_text})
            return metric, _parse_score(str(reply))
        except Exception as e:
            retryable = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if retryable and attempt == 0:
                await asyncio.sleep(25)  # free-tier per-minute budget reset
                continue
            return metric, None
    return metric, None


@traceable(name="dm_evaluation")
async def evaluate_turn(
    query: str,
    answer: str,
    lore_docs: list,
    campaign_docs: list,
    reference: str | None = None,
    model: str | None = None,
) -> dict:
    """Score one turn on the base rubrics (+ reference metrics if given)."""
    resolved_model = await resolve_model(model)
    judge_chain = _build_judge_chain(resolved_model)
    contexts = _build_contexts(lore_docs, campaign_docs)
    metrics = BASE_METRICS + (REFERENCE_METRICS if reference else [])
    key = _judge_cache_key(query, answer, contexts, reference, metrics)
    if key in _JUDGE_CACHE:
        _JUDGE_CACHE.move_to_end(key)
        return dict(_JUDGE_CACHE[key])
    results = await asyncio.gather(*[
        _score_metric(judge_chain, m, query, answer, contexts, reference) for m in metrics
    ])
    scores = dict(results)
    if all(v is None for v in scores.values()):
        raise RuntimeError("all judge calls failed (see server log / quota)")
    _JUDGE_CACHE[key] = scores
    while len(_JUDGE_CACHE) > settings.eval_cache_size:
        _JUDGE_CACHE.popitem(last=False)
    return scores


async def evaluate_without_reference(
    query: str, answer: str, lore_docs: list, campaign_docs: list,
    model: str | None = None,
) -> dict:
    return await evaluate_turn(query, answer, lore_docs, campaign_docs, model=model)


async def evaluate_with_reference(
    query: str, answer: str, lore_docs: list, campaign_docs: list, reference: str,
    model: str | None = None,
) -> dict:
    return await evaluate_turn(query, answer, lore_docs, campaign_docs, reference, model=model)
