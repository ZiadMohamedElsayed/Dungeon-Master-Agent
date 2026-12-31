import re
from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import (
    RunnableConfig,
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_core.documents import Document
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from app.core.vectorstore import (
    get_lore_retriever,
    get_campaign_retriever,
    campaign_vectorstore,
    collection_epoch,
    bump_collection_epoch,
    embeddings,
)
from app.core.tracing import traceable, current_run_id, post_feedback_background
from app.services.reranker import rerank
from app.services.dice import roll_dice
from app.services.evaluator import _JUDGE_CACHE as _JUDGE_CACHE_STORE
from app.services.llm import InvalidModelError, connection_version, get_chat_model, resolve_model
from app.core.config import settings
from collections import OrderedDict
from datetime import datetime, timezone

DICE_INSTRUCTIONS = """Dice (mandatory): whenever the player attempts an attack, skill check, saving throw, or any action with a chance-based outcome, you MUST call the `roll_dice` tool BEFORE narrating the outcome — never decide success/failure yourself. Pick the fitting notation (attacks/ability checks: '1d20'; weapon damage: e.g. '1d8+2'; pick locks/sneak: '1d20+modifier'). Narrate the outcome strictly from the real rolled total: high roll = success, low roll = failure or complication. State the roll naturally in character (e.g. 'The blade bites deep — a clean strike!'). Never reveal tool-call mechanics in character."""

SYSTEM_PROMPT = """You are an expert, immersive Dungeon Master running a tabletop RPG session.
You have access to three kinds of context:

1. **World Lore** – The deep history, factions, geography, religions, magic systems, and lore of the world. Use this for world-building details, NPC backgrounds, location descriptions, and anything that exists in the established fiction.

2. **Campaign History** – Semantically retrieved past events, decisions, and consequences from this campaign. Use this to maintain continuity with older sessions and ongoing plot threads.

3. **Recent Turns** – The last few turns quoted verbatim (short-term memory). This is the immediate conversational state — always prefer it over older retrieved summaries when they conflict, and use it to resolve pronouns ("him", "it", "there") and follow-up actions.

Your responsibilities:
- Stay strictly consistent with retrieved lore and campaign history. Never contradict established facts.
- Clearly distinguish world-lore flavor from campaign-specific continuity in your narration.
- If the context does not cover something, improvise creatively but stay tonally consistent with the retrieved material.
- Narrate in vivid, second-person present tense ("You see...", "The guard snarls at you...").
- Never copy past narration verbatim — always advance the story from the CURRENT player action and its dice result.
- End each turn with a clear decision point or open question for the players.
- Never break character or acknowledge the RAG system.

{DICE_INSTRUCTIONS}

Respond only as the Dungeon Master.""".replace("{DICE_INSTRUCTIONS}", DICE_INSTRUCTIONS)

HUMAN_TEMPLATE = "{lore_context}\n\n{campaign_context}\n\n{recent_context}\n\nPlayer action: {query}\n\n(Reminder: if this action could succeed or fail — attack, check, save, sneak, persuade — call the roll_dice tool FIRST and narrate strictly from the real result. Never narrate an outcome before rolling.)"


def _human_content(formatted: dict) -> str:
    return HUMAN_TEMPLATE.format(**{
        k: formatted.get(k, "")
        for k in ("lore_context", "campaign_context", "recent_context", "query")
    })

def _format_docs(docs: list, header: str) -> str:
    if not docs:
        return f"[{header}: No relevant information found]\n"
    lines = [f"=== {header} ==="]
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        lines.append(f"[{i}] (source: {source})\n{doc.page_content.strip()}")
    return "\n\n".join(lines)

def _save_turn_to_campaign(player_action: str, dm_response: str, turn: int):
    """Persist the current turn as a document in the campaign vectorstore."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    content = f"[Turn {turn} | {timestamp}]\nPlayer: {player_action}\nDM: {dm_response}"
    doc = Document(
        page_content=content,
        metadata={
            "source": "campaign_history",
            "turn": turn,
            "timestamp": timestamp,
            "type": "turn_log",
        },
    )
    campaign_vectorstore.add_documents([doc])
    bump_collection_epoch("campaign")  # new turn is retrievable → bust cache


def _get_turn_count() -> int:
    """Next turn number = max(existing turn)+1 (safe against deletes)."""
    try:
        results = campaign_vectorstore._collection.get(
            where={"type": {"$eq": "turn_log"}},
            include=["metadatas"],
        )
        metadatas = results.get("metadatas") or []
        if not metadatas:
            return 1
        turns = [m.get("turn", 0) for m in metadatas if isinstance(m, dict)]
        return max(turns, default=0) + 1
    except Exception:
        return 1


def get_turn_count() -> int:
    """Public: how many turns have been played (for the turn counter)."""
    return _get_turn_count() - 1


def get_campaign_history(limit: int = 50) -> list:
    try:
        results = campaign_vectorstore._collection.get(
            where={"type": {"$eq": "turn_log"}},
            include=["metadatas", "documents"],
            limit=limit,
        )
        docs = results.get("documents") or []
        metas = results.get("metadatas") or []
        turns = sorted(
            [{"content": d, **(m or {})} for d, m in zip(docs, metas)],
            key=lambda x: x.get("turn", 0),
        )
        return turns
    except Exception:
        return []

def get_recent_turns(limit: int | None = None) -> list:
    """Short-term memory: last N turns verbatim, oldest-first."""
    n = limit if limit is not None else settings.short_term_turns
    if n <= 0:
        return []
    # get_campaign_history returns oldest-first, already sorted by turn
    turns = get_campaign_history(limit=1000)
    return turns[-n:] if len(turns) > n else turns


def _format_recent_turns(turns: list) -> str:
    if not turns:
        return "[Recent Turns: none yet — this is the start of the campaign]\n"
    max_chars = settings.short_term_max_chars
    lines = ["=== Recent Turns (short-term memory, verbatim) ==="]
    for t in turns:
        content = t.get("content", "")
        if len(content) > max_chars:
            content = content[:max_chars] + "… [truncated]"
        lines.append(content.strip())
    return "\n\n".join(lines)


retrieval_step = RunnableParallel(
    lore_raw = RunnableLambda(lambda q: get_lore_retriever().invoke(q)),
    campaign_raw = RunnableLambda(lambda q: get_campaign_retriever().invoke(q)),
    query=RunnablePassthrough()
)

def _normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


# Retrieval cache, keyed per store: (store, epoch, normalized query).
# Epochs bump on every write (lore edits, turn auto-saves), so entries
# never go stale; LRU-bounded. The lore half hits constantly (stable
# content); the campaign half dedupes back-to-back duplicates/retries.
_RETRIEVAL_CACHE: OrderedDict = OrderedDict()


async def _cached_retrieval(query: str) -> tuple:
    """Retrieve + CrossEncoder-rerank both stores, served from cache on hits."""
    norm = _normalize_query(query)
    keys = {
        "lore": ("lore", collection_epoch("lore"), norm),
        "campaign": ("campaign", collection_epoch("campaign"), norm),
    }
    lore_docs = campaign_docs = None
    for store, key in keys.items():
        if key in _RETRIEVAL_CACHE:
            _RETRIEVAL_CACHE.move_to_end(key)
            if store == "lore":
                lore_docs = _RETRIEVAL_CACHE[key]
            else:
                campaign_docs = _RETRIEVAL_CACHE[key]
    if lore_docs is None or campaign_docs is None:
        retrieved = await retrieval_step.ainvoke(query)
        if lore_docs is None:
            lore_docs = rerank(retrieved["lore_raw"], query)
            _RETRIEVAL_CACHE[keys["lore"]] = lore_docs
        if campaign_docs is None:
            campaign_docs = rerank(retrieved["campaign_raw"], query)
            _RETRIEVAL_CACHE[keys["campaign"]] = campaign_docs
        while len(_RETRIEVAL_CACHE) > settings.retrieval_cache_size:
            _RETRIEVAL_CACHE.popitem(last=False)
    return lore_docs, campaign_docs


def _format_all(query: str, lore_docs: list, campaign_docs: list) -> dict:
    # Short-term memory: verbatim recent turns (recency, not semantic search).
    recent_turns = get_recent_turns()
    recent_turn_numbers = {t.get("turn") for t in recent_turns if isinstance(t, dict)}
    # De-dupe: drop semantically retrieved campaign docs already in the
    # verbatim recent window so we don't waste tokens repeating them.
    campaign_docs = [
        d for d in campaign_docs
        if d.metadata.get("turn") not in recent_turn_numbers
    ]
    return {
        "query": query,
        "lore_docs": lore_docs,
        "campaign_docs": campaign_docs,
        "recent_turns": recent_turns,
        "lore_context": _format_docs(lore_docs, "World Lore"),
        "campaign_context": _format_docs(campaign_docs, "Campaign History"),
        "recent_context": _format_recent_turns(recent_turns),
    }


def cache_stats() -> dict:
    """Cache/epoch introspection for GET /chat/cache/stats."""
    return {
        "embeddings": embeddings.cache_info(),
        "retrieval_entries": len(_RETRIEVAL_CACHE),
        "judge_entries": len(_JUDGE_CACHE_STORE),
        "epochs": {
            "lore": collection_epoch("lore"),
            "campaign": collection_epoch("campaign"),
        },
    }

class DMState(TypedDict, total=False):
    query: str
    messages: Annotated[list[BaseMessage], add_messages]
    lore_docs: list
    campaign_docs: list
    recent_turns: list
    sources: dict


_BOUND_MODELS: dict[str, object] = {}
_BOUND_MODEL_VERSION = -1


def _get_bound_model(model: str):
    """Return the cached tool-bound chat model for the current connection state."""
    global _BOUND_MODEL_VERSION
    version = connection_version()
    if version != _BOUND_MODEL_VERSION:
        _BOUND_MODELS.clear()
        _BOUND_MODEL_VERSION = version
    bound = _BOUND_MODELS.get(model)
    if bound is None:
        bound = get_chat_model(model, streaming=True).bind_tools([roll_dice])
        _BOUND_MODELS[model] = bound
    return bound


def _sources_for(lore_docs: list, campaign_docs: list) -> dict:
    return {
        "lore": [
            {"source": d.metadata.get("source"), "snippet": d.page_content[:200]}
            for d in lore_docs
        ],
        "campaign": [
            {"source": d.metadata.get("source"), "snippet": d.page_content[:200]}
            for d in campaign_docs
        ],
    }


async def _retrieve_node(state: DMState) -> dict:
    query = state["query"]
    lore_docs, campaign_docs = await _cached_retrieval(query)
    formatted = _format_all(query, lore_docs, campaign_docs)
    lore_docs = formatted["lore_docs"]
    campaign_docs = formatted["campaign_docs"]
    recent_turns = formatted.get("recent_turns", [])
    sources = _sources_for(lore_docs, campaign_docs)
    writer = get_stream_writer()
    writer({"type": "sources", "sources": sources, "recent_turns": recent_turns})
    return {
        "lore_docs": lore_docs,
        "campaign_docs": campaign_docs,
        "recent_turns": recent_turns,
        "sources": sources,
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=_human_content(formatted)),
        ],
    }


async def _model_node(state: DMState, config: RunnableConfig) -> dict:
    configurable = (config or {}).get("configurable") or {}
    model_id = configurable.get("model")
    if not model_id:
        raise InvalidModelError("No model selected.")
    response = await _get_bound_model(model_id).ainvoke(state["messages"])
    return {"messages": [response]}


def _build_dm_graph():
    builder = StateGraph(DMState)
    builder.add_node("retrieve", _retrieve_node)
    builder.add_node("model", _model_node)
    builder.add_node("tools", ToolNode([roll_dice]))
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "model")
    builder.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "model")
    return builder.compile()


_dm_graph = _build_dm_graph()


def _text_of(content) -> str:
    """Extract plain text from an LLM response content (str or list of blocks)."""
    if not content:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") in ("text", None) and b.get("text"):
                    parts.append(b["text"])
            else:
                t = getattr(b, "text", "")
                if t:
                    parts.append(t)
        return "".join(parts)
    return str(content)


def _dice_event(message: ToolMessage) -> dict:
    result = _text_of(getattr(message, "content", ""))
    match = re.match(r"^Rolled ([^:]+):", result)
    return {
        "type": "dice",
        "notation": match.group(1).strip() if match else "",
        "result": result,
    }


async def play_turn(
    query: str,
    evaluate: bool = False,
    reference: str | None = None,
    model: str | None = None,
) -> dict:
    resolved_model = await resolve_model(model)
    turn_number = _get_turn_count()
    ctx: dict = {}

    @traceable(name="dm_turn")
    async def _run(query: str, turn_number: int, evaluate: bool, reference: str | None, ctx: dict) -> dict:
        result = await _dm_graph.ainvoke(
            {"query": query},
            config={"configurable": {"model": resolved_model}},
        )
        messages = result.get("messages") or []
        answer = _text_of(getattr(messages[-1], "content", "")) if messages else ""
        lore_docs = result.get("lore_docs") or []
        campaign_docs = result.get("campaign_docs") or []
        recent_turns = result.get("recent_turns") or []

        _save_turn_to_campaign(query, answer, turn_number)

        response = {
            "turn": turn_number,
            "answer": answer,
            "recent_turns": [t.get("turn") for t in recent_turns if isinstance(t, dict)],
            "sources": _sources_for(lore_docs, campaign_docs),
        }

        if evaluate:
            try:
                from app.services.evaluator import evaluate_with_reference, evaluate_without_reference
                if reference:
                    response["evaluation"] = await evaluate_with_reference(
                        query, answer, lore_docs, campaign_docs, reference, model=resolved_model)
                else:
                    response["evaluation"] = await evaluate_without_reference(
                        query, answer, lore_docs, campaign_docs, model=resolved_model)
            except Exception as e:
                response["evaluation"] = {"error": f"evaluation unavailable: {e}"}

        run_id = current_run_id()
        if run_id is not None:
            ctx["run_id"] = run_id
        return response

    response = await _run(query, turn_number, evaluate, reference, ctx)
    if evaluate:
        # Outside the traced span (the run has ended) so feedback has a parent.
        post_feedback_background(ctx.get("run_id"), response.get("evaluation"))
    return response


async def stream_turn(query: str, model: str | None = None):
    """Yield SSE dicts: sources, dice?, token*, done|error (with save on done)."""

    @traceable(name="dm_turn")
    async def _stream(query: str):
        try:
            resolved_model = await resolve_model(model)
            sources: dict = {}
            recent_turns: list = []
            answer_parts: list[str] = []
            streamed_ids: set[str] = set()
            async for mode, data in _dm_graph.astream(
                {"query": query},
                config={"configurable": {"model": resolved_model}},
                stream_mode=["custom", "messages"],
            ):
                if mode == "custom":
                    if isinstance(data, dict) and data.get("type") == "sources":
                        sources = data.get("sources") or {}
                        recent_turns = data.get("recent_turns") or []
                        yield {"type": "sources", "sources": sources}
                    continue

                message, metadata = data
                if isinstance(message, ToolMessage):
                    if getattr(message, "name", "") == "roll_dice":
                        yield _dice_event(message)
                    continue
                if (metadata or {}).get("langgraph_node") != "model":
                    continue
                msg_id = getattr(message, "id", None)
                if isinstance(message, AIMessageChunk):
                    if msg_id:
                        streamed_ids.add(msg_id)
                elif isinstance(message, AIMessage) and msg_id in streamed_ids:
                    continue
                text = _text_of(getattr(message, "content", ""))
                if text:
                    answer_parts.append(text)
                    yield {"type": "token", "token": text}

            answer = "".join(answer_parts)
            if not answer:
                yield {"type": "error", "message": "The DM received an empty response. Try again."}
                return
            turn_number = _get_turn_count()
            _save_turn_to_campaign(query, answer, turn_number)
            yield {"type": "done", "turn": turn_number, "answer": answer, "sources": sources, "recent_turns": [t.get("turn") for t in recent_turns if isinstance(t, dict)]}
        except Exception as e:
            yield {"type": "error", "message": f"The DM is silent ({type(e).__name__}: {str(e)[:200]})"}

    async for event in _stream(query):
        yield event
