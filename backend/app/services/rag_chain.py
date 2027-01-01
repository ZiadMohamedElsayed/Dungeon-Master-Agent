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
from langchain_core.runnables import RunnableConfig
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from app.core.vectorstore import get_lore_retriever, collection_epoch, embeddings
from app.core.tracing import traceable, current_run_id, post_feedback_background
from app.services.reranker import rerank
from app.services.dice import roll_dice
from app.services.evaluator import _JUDGE_CACHE as _JUDGE_CACHE_STORE
from app.services.llm import InvalidModelError, connection_version, get_chat_model, resolve_model
from app.services import games as game_store
from app.core.config import settings
from collections import OrderedDict

DICE_INSTRUCTIONS = """Dice (mandatory): whenever the player attempts an attack, skill check, saving throw, or any action with a chance-based outcome, you MUST call the `roll_dice` tool BEFORE narrating the outcome — never decide success/failure yourself. Pick the fitting notation (attacks/ability checks: '1d20'; weapon damage: e.g. '1d8+2'; pick locks/sneak: '1d20+modifier'). Narrate the outcome strictly from the real rolled total: high roll = success, low roll = failure or complication. State the roll naturally in character (e.g. 'The blade bites deep — a clean strike!'). Never reveal tool-call mechanics in character."""

ENDGAME_INSTRUCTIONS = """Endgame (rare): when the party's quest reaches a clear, satisfying conclusion (the villain is defeated, the goal is achieved, or the story has truly ended), write a closing narration and call the `end_game` tool with a short reason. Do not call `end_game` mid-adventure or just because a scene ended."""

SYSTEM_PROMPT = """You are an expert, immersive Dungeon Master running a tabletop RPG session.
You have access to three kinds of context:

1. **World Lore** – The deep history, factions, geography, religions, magic systems, and lore of the world. Use this for world-building details, NPC backgrounds, location descriptions, and anything that exists in the established fiction.

2. **Campaign Summary** – A rolling summary of older events, decisions, and consequences from this game. Use this to maintain continuity with earlier parts of the story.

3. **Recent Turns** – The last few turns quoted verbatim (short-term memory). This is the immediate conversational state — always prefer it over the older summary when they conflict, and use it to resolve pronouns ("him", "it", "there") and follow-up actions.

Your responsibilities:
- Stay strictly consistent with retrieved lore and campaign summary. Never contradict established facts.
- Clearly distinguish world-lore flavor from campaign-specific continuity in your narration.
- If the context does not cover something, improvise creatively but stay tonally consistent with the retrieved material.
- Narrate in vivid, second-person present tense ("You see...", "The guard snarls at you...").
- Never copy past narration verbatim — always advance the story from the CURRENT player action and its dice result.
- End each turn with a clear decision point or open question for the players.
- Never break character or acknowledge the RAG system.

{DICE_INSTRUCTIONS}

{ENDGAME_INSTRUCTIONS}

Respond only as the Dungeon Master.""".replace("{DICE_INSTRUCTIONS}", DICE_INSTRUCTIONS).replace("{ENDGAME_INSTRUCTIONS}", ENDGAME_INSTRUCTIONS)

HUMAN_TEMPLATE = "{lore_context}\n\n{campaign_context}\n\n{recent_context}\n\nPlayer action: {query}\n\n(Reminder: if this action could succeed or fail — attack, check, save, sneak, persuade — call the roll_dice tool FIRST and narrate strictly from the real result. Never narrate an outcome before rolling.)"

OPENING_INSTRUCTIONS = (
    "This is the opening scene of a brand-new adventure. Introduce the setting and an immediate "
    "inciting situation or call to action drawn from the World Lore when relevant, then end with a "
    "clear decision point inviting the players to act. Do not roll dice and do not end the game."
)

OPENING_TEMPLATE = "{lore_context}\n\n{campaign_context}\n\n{recent_context}\n\nGame title: {title}\n\n{opening_instructions}"

END_GAME_PREFIX = "Game ended: "


@tool
def end_game(reason: str) -> str:
    """Call only when the adventure has reached a true conclusion. Ends the game with a concise reason."""
    return f"{END_GAME_PREFIX}{reason}"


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


def _format_summary(summary: dict | None) -> str:
    if not summary or not summary.get("summary_text"):
        return "[Campaign Summary: none yet — this is the beginning of the adventure]\n"
    return f"=== Campaign Summary (through turn {summary['up_to_turn']}) ===\n{summary['summary_text'].strip()}"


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


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


# Retrieval cache, keyed per store: (store, epoch, normalized query).
# Epochs bump on every write (lore edits), so entries never go stale; LRU-bounded.
_RETRIEVAL_CACHE: OrderedDict = OrderedDict()


async def _cached_retrieval(query: str) -> list:
    """Retrieve + CrossEncoder-rerank world lore, served from cache on hits."""
    norm = _normalize_query(query)
    key = ("lore", collection_epoch("lore"), norm)
    if key in _RETRIEVAL_CACHE:
        _RETRIEVAL_CACHE.move_to_end(key)
        return _RETRIEVAL_CACHE[key]
    raw = await get_lore_retriever().ainvoke(query)
    lore_docs = rerank(raw, query)
    _RETRIEVAL_CACHE[key] = lore_docs
    while len(_RETRIEVAL_CACHE) > settings.retrieval_cache_size:
        _RETRIEVAL_CACHE.popitem(last=False)
    return lore_docs


def _summary_and_recent(game_id: str) -> tuple[dict | None, list]:
    summary = game_store.latest_summary(game_id)
    recent = game_store.get_recent_turns(game_id, settings.short_term_turns)
    return summary, recent


def _context_docs(summary: dict | None, recent: list) -> list:
    docs = []
    if summary and summary.get("summary_text"):
        docs.append(Document(
            page_content=summary["summary_text"],
            metadata={"source": f"campaign_summary_turn_{summary['up_to_turn']}"},
        ))
    for t in recent:
        docs.append(Document(
            page_content=t.get("content", ""),
            metadata={"source": f"turn_{t.get('turn')}"},
        ))
    return docs


def _format_all(game_id: str, query: str, lore_docs: list) -> dict:
    summary, recent_turns = _summary_and_recent(game_id)
    return {
        "query": query,
        "lore_docs": lore_docs,
        "summary": summary,
        "recent_turns": recent_turns,
        "campaign_docs": _context_docs(summary, recent_turns),
        "lore_context": _format_docs(lore_docs, "World Lore"),
        "campaign_context": _format_summary(summary),
        "recent_context": _format_recent_turns(recent_turns),
    }


def cache_stats() -> dict:
    """Cache/epoch introspection for GET /chat/cache/stats."""
    return {
        "embeddings": embeddings.cache_info(),
        "retrieval_entries": len(_RETRIEVAL_CACHE),
        "judge_entries": len(_JUDGE_CACHE_STORE),
        "epochs": {"lore": collection_epoch("lore")},
    }


class DMState(TypedDict, total=False):
    game_id: str
    query: str
    opening: bool
    title: str
    messages: Annotated[list[BaseMessage], add_messages]
    lore_docs: list
    campaign_docs: list
    recent_turns: list
    summary: dict | None
    sources: dict


_BOUND_MODELS: dict[str, object] = {}
_PLAIN_MODELS: dict[str, object] = {}
_BOUND_MODEL_VERSION = -1


def _clear_model_caches_if_stale() -> None:
    global _BOUND_MODEL_VERSION
    version = connection_version()
    if version != _BOUND_MODEL_VERSION:
        _BOUND_MODELS.clear()
        _PLAIN_MODELS.clear()
        _BOUND_MODEL_VERSION = version


def _get_bound_model(model: str):
    """Return the cached tool-bound chat model for the current connection state."""
    _clear_model_caches_if_stale()
    bound = _BOUND_MODELS.get(model)
    if bound is None:
        bound = get_chat_model(model, streaming=True).bind_tools([roll_dice, end_game])
        _BOUND_MODELS[model] = bound
    return bound


def _get_plain_model(model: str):
    """Return the cached chat model without tools (used for opening narration)."""
    _clear_model_caches_if_stale()
    plain = _PLAIN_MODELS.get(model)
    if plain is None:
        plain = get_chat_model(model, streaming=True)
        _PLAIN_MODELS[model] = plain
    return plain


def _sources_for(lore_docs: list, summary: dict | None, recent_turns: list) -> dict:
    return {
        "lore": [
            {"source": d.metadata.get("source"), "snippet": d.page_content[:200]}
            for d in lore_docs
        ],
        "summary": (
            {
                "up_to_turn": summary.get("up_to_turn"),
                "snippet": summary.get("summary_text", "")[:400],
            }
            if summary
            else None
        ),
        "recent": [
            {"turn": t.get("turn"), "snippet": t.get("content", "")[:200]}
            for t in recent_turns
        ],
    }


async def _retrieve_node(state: DMState) -> dict:
    query = state["query"]
    game_id = state["game_id"]
    writer = get_stream_writer()
    writer({"type": "status", "stage": "retrieving_lore", "label": "Consulting the world lore..."})
    lore_docs = await _cached_retrieval(query)
    formatted = _format_all(game_id, query, lore_docs)
    summary = formatted["summary"]
    recent_turns = formatted["recent_turns"]
    campaign_docs = formatted["campaign_docs"]
    sources = _sources_for(lore_docs, summary, recent_turns)
    writer({"type": "sources", "sources": sources, "recent_turns": recent_turns})
    if state.get("opening"):
        human = OPENING_TEMPLATE.format(
            lore_context=formatted["lore_context"],
            campaign_context=formatted["campaign_context"],
            recent_context=formatted["recent_context"],
            title=state.get("title") or "New Adventure",
            opening_instructions=OPENING_INSTRUCTIONS,
        )
    else:
        human = _human_content(formatted)
    return {
        "lore_docs": lore_docs,
        "campaign_docs": campaign_docs,
        "recent_turns": recent_turns,
        "summary": summary,
        "sources": sources,
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=human),
        ],
    }


async def _model_node(state: DMState, config: RunnableConfig) -> dict:
    configurable = (config or {}).get("configurable") or {}
    model_id = configurable.get("model")
    if not model_id:
        raise InvalidModelError("No model selected.")
    writer = get_stream_writer()
    messages = state["messages"]
    if state.get("opening"):
        writer({"type": "status", "stage": "weaving_opening", "label": "Weaving the opening scene..."})
    elif messages and isinstance(messages[-1], ToolMessage):
        writer({"type": "status", "stage": "narrating_outcome", "label": "Narrating the outcome..."})
    else:
        writer({"type": "status", "stage": "thinking", "label": "The Dungeon Master is thinking..."})
    model_obj = _get_plain_model(model_id) if state.get("opening") else _get_bound_model(model_id)
    response = await model_obj.ainvoke(messages)
    return {"messages": [response]}


def _route_after_model(state: DMState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


def _route_after_tools(state: DMState) -> str:
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and getattr(last, "name", "") == "end_game":
        return END
    return "model"


_tool_executor = ToolNode([roll_dice, end_game])


async def _tools_node(state: DMState, config: RunnableConfig) -> dict:
    writer = get_stream_writer()
    last = state["messages"][-1] if state.get("messages") else None
    for call in getattr(last, "tool_calls", None) or []:
        name = call.get("name") if isinstance(call, dict) else None
        if name == "roll_dice":
            writer({"type": "status", "stage": "rolling_dice", "label": "Rolling the dice..."})
        elif name == "end_game":
            writer({"type": "status", "stage": "ending_game", "label": "Bringing the adventure to a close..."})
    return await _tool_executor.ainvoke(state, config)


def _build_dm_graph():
    builder = StateGraph(DMState)
    builder.add_node("retrieve", _retrieve_node)
    builder.add_node("model", _model_node)
    builder.add_node("tools", _tools_node)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "model")
    builder.add_conditional_edges("model", _route_after_model, {"tools": "tools", END: END})
    builder.add_conditional_edges("tools", _route_after_tools, {"model": "model", END: END})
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


def _end_reason(message: ToolMessage) -> str:
    text = _text_of(getattr(message, "content", ""))
    if text.startswith(END_GAME_PREFIX):
        return text[len(END_GAME_PREFIX):].strip()
    return text.strip() or "The adventure concluded."


def _last_ai_text(messages: list) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _text_of(getattr(message, "content", ""))
            if text:
                return text
    return ""


def _tool_outcomes(messages: list) -> tuple[list[dict], bool, str | None]:
    dice = []
    ended = False
    end_reason = None
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        name = getattr(message, "name", "")
        if name == "roll_dice":
            event = _dice_event(message)
            dice.append({"notation": event["notation"], "result": event["result"]})
        elif name == "end_game":
            ended = True
            end_reason = _end_reason(message)
    return dice, ended, end_reason


async def maybe_summarize(game_id: str, model: str) -> dict | None:
    """Fold new turns into the rolling campaign summary when the char budget is exceeded."""
    try:
        summary = game_store.latest_summary(game_id)
        after_turn = summary["up_to_turn"] if summary else 0
        rows = game_store.get_messages_after_turn(game_id, after_turn)
        if not rows:
            return None
        lines = []
        for row in rows:
            speaker = "Player" if row["role"] == "player" else "DM"
            lines.append(f"[Turn {row['turn']}] {speaker}: {row['content']}")
        transcript = "\n".join(lines)
        if len(transcript) < settings.summary_trigger_chars:
            return None
        previous = summary["summary_text"] if summary else "(none)"
        prompt = (
            "Update the rolling campaign summary for this tabletop RPG game. "
            "Keep established facts, NPCs, decisions, consequences, and open plot threads. "
            f"Stay under {settings.summary_max_chars} characters. Return only the summary.\n\n"
            f"Previous summary:\n{previous}\n\n"
            f"New transcript:\n{transcript}"
        )
        response = await get_chat_model(model, temperature=0).ainvoke([
            SystemMessage(content="You summarize tabletop RPG campaign events concisely."),
            HumanMessage(content=prompt),
        ])
        new_summary = _text_of(getattr(response, "content", "")).strip()
        if not new_summary:
            return None
        new_summary = new_summary[: settings.summary_max_chars]
        up_to_turn = max(row["turn"] for row in rows)
        return game_store.save_summary(game_id, up_to_turn, new_summary)
    except Exception:
        return None


def _opening_payload(game: dict) -> dict:
    title = game.get("title") or "New Adventure"
    return {
        "query": f"{title} — setting, locations, characters, and adventure hook",
        "game_id": game["id"],
        "opening": True,
        "title": title,
    }


async def open_game(game_id: str, model: str | None = None) -> dict | None:
    """Generate and persist the opening DM narration for a newly started game."""
    game = game_store.get_game(game_id)
    if game is None:
        return None
    resolved_model = await resolve_model(model or game.get("model"))
    result = await _dm_graph.ainvoke(
        _opening_payload(game),
        config={"configurable": {"model": resolved_model}},
    )
    messages = result.get("messages") or []
    answer = _last_ai_text(messages)
    if not answer.strip():
        return None
    return game_store.save_dm_message(
        game_id,
        answer,
        0,
        sources=result.get("sources") or {},
        dice=[],
        ended=False,
    )


async def stream_open_game(game_id: str, model: str | None = None):
    """Stream the opening scene as SSE-like events: status, sources, token, done|error."""
    game = game_store.get_game(game_id)
    if game is None:
        yield {"type": "error", "message": "Game not found."}
        return
    try:
        resolved_model = await resolve_model(model or game.get("model"))
        sources: dict = {}
        answer_parts: list[str] = []
        streamed_ids: set[str] = set()
        async for mode, data in _dm_graph.astream(
            _opening_payload(game),
            config={"configurable": {"model": resolved_model}},
            stream_mode=["custom", "messages"],
        ):
            if mode == "custom":
                if isinstance(data, dict):
                    if data.get("type") == "sources":
                        sources = data.get("sources") or {}
                        yield {"type": "sources", "sources": sources}
                    elif data.get("type") == "status":
                        yield data
                continue

            message, metadata = data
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
        if not answer.strip():
            yield {"type": "error", "message": "The Dungeon Master had nothing to say."}
            return
        row = game_store.save_dm_message(
            game_id,
            answer,
            0,
            sources=sources,
            dice=[],
            ended=False,
        )
        yield {
            "type": "done",
            "turn": 0,
            "answer": answer,
            "sources": sources,
            "dice": [],
            "dm_seq": row["game_seq"],
            "game_status": "active",
        }
    except Exception as e:
        yield {"type": "error", "message": f"The Dungeon Master is silent ({type(e).__name__}: {str(e)[:200]})"}


async def play_turn(
    game_id: str,
    query: str,
    evaluate: bool = False,
    reference: str | None = None,
    model: str | None = None,
    player_name: str | None = None,
    user_id: str | None = None,
) -> dict:
    resolved_model = await resolve_model(model)
    player_row, turn_number = game_store.add_player_message(
        game_id, query, player_name=player_name, user_id=user_id
    )
    ctx: dict = {}

    @traceable(name="dm_turn")
    async def _run(query: str, turn_number: int, evaluate: bool, reference: str | None, ctx: dict) -> dict:
        result = await _dm_graph.ainvoke(
            {"query": query, "game_id": game_id},
            config={"configurable": {"model": resolved_model}},
        )
        messages = result.get("messages") or []
        dice, ended, end_reason = _tool_outcomes(messages)
        answer = _last_ai_text(messages)
        if not answer and ended:
            answer = end_reason or "The adventure concludes."
        lore_docs = result.get("lore_docs") or []
        campaign_docs = result.get("campaign_docs") or []
        recent_turns = result.get("recent_turns") or []

        dm_row = game_store.save_dm_message(
            game_id,
            answer,
            turn_number,
            sources=result.get("sources") or {},
            dice=dice,
            ended=ended,
            end_reason=end_reason,
        )
        await maybe_summarize(game_id, resolved_model)

        response = {
            "turn": turn_number,
            "answer": answer,
            "recent_turns": [t.get("turn") for t in recent_turns if isinstance(t, dict)],
            "sources": result.get("sources") or _sources_for(lore_docs, None, recent_turns),
            "dice": dice,
            "ended": ended,
            "end_reason": end_reason,
            "game_status": "ended" if ended else "active",
            "player_seq": player_row["game_seq"],
            "dm_seq": dm_row["game_seq"],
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

    try:
        response = await _run(query, turn_number, evaluate, reference, ctx)
    except Exception:
        game_store.delete_message(game_id, player_row["game_seq"])
        raise
    if evaluate:
        # Outside the traced span (the run has ended) so feedback has a parent.
        post_feedback_background(ctx.get("run_id"), response.get("evaluation"))
    return response


async def stream_turn(
    game_id: str,
    query: str,
    model: str | None = None,
    player_name: str | None = None,
    user_id: str | None = None,
):
    """Yield SSE dicts: sources, dice?, token*, done|error (with save on done)."""

    @traceable(name="dm_turn")
    async def _stream(query: str, resolved_model: str, player_row: dict, turn_number: int):
        try:
            sources: dict = {}
            recent_turns: list = []
            answer_parts: list[str] = []
            dice: list[dict] = []
            ended = False
            end_reason: str | None = None
            streamed_ids: set[str] = set()
            async for mode, data in _dm_graph.astream(
                {"query": query, "game_id": game_id},
                config={"configurable": {"model": resolved_model}},
                stream_mode=["custom", "messages"],
            ):
                if mode == "custom":
                    if isinstance(data, dict):
                        if data.get("type") == "sources":
                            sources = data.get("sources") or {}
                            recent_turns = data.get("recent_turns") or []
                            yield {"type": "sources", "sources": sources}
                        elif data.get("type") == "status":
                            yield data
                    continue

                message, metadata = data
                if isinstance(message, ToolMessage):
                    name = getattr(message, "name", "")
                    if name == "roll_dice":
                        event = _dice_event(message)
                        dice.append({"notation": event["notation"], "result": event["result"]})
                        yield event
                    elif name == "end_game":
                        ended = True
                        end_reason = _end_reason(message)
                        yield {"type": "ended", "reason": end_reason}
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
            if not answer and ended:
                answer = end_reason or "The adventure concludes."
            if not answer:
                game_store.delete_message(game_id, player_row["game_seq"])
                yield {"type": "error", "message": "The DM received an empty response. Try again."}
                return
            dm_row = game_store.save_dm_message(
                game_id,
                answer,
                turn_number,
                sources=sources,
                dice=dice,
                ended=ended,
                end_reason=end_reason,
            )
            await maybe_summarize(game_id, resolved_model)
            yield {
                "type": "done",
                "turn": turn_number,
                "answer": answer,
                "sources": sources,
                "recent_turns": [t.get("turn") for t in recent_turns if isinstance(t, dict)],
                "dice": [e for e in dice],
                "ended": ended,
                "end_reason": end_reason,
                "game_status": "ended" if ended else "active",
                "player_seq": player_row["game_seq"],
                "dm_seq": dm_row["game_seq"],
            }
        except Exception as e:
            game_store.delete_message(game_id, player_row["game_seq"])
            yield {"type": "error", "message": f"The DM is silent ({type(e).__name__}: {str(e)[:200]})"}

    resolved_model = await resolve_model(model)
    player_row, turn_number = game_store.add_player_message(
        game_id, query, player_name=player_name, user_id=user_id
    )
    async for event in _stream(query, resolved_model, player_row, turn_number):
        yield event
