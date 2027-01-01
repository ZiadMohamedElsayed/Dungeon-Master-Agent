# Dungeon Master Agent

An AI-powered Dungeon Master for running tabletop RPG sessions as **multiplayer games**. Each chat is a separate game with its own shared transcript, rolling campaign summary, player roster, and model. The agent draws from a **World Lore** knowledge base (ChromaDB), recent verbatim turns, and a rolling Postgres summary to narrate consistent, contextually grounded sessions. Chance-based outcomes are decided by real dice rolls through a `roll_dice` tool, and responses stream to the UI token by token with live progress steps.

---

## Architecture Overview

```
World Lore (.pdf/.md/.txt)
        │  upload → chunk → embed
        ▼
  ChromaDB (lore only) ── retrieve → CrossEncoder rerank ──┐
                                                           │
Player Action (POST /chat/, game_id)                       │
        │                                                  │
        ▼                                                  ▼
   FastAPI Backend ──────────► LangGraph DM Agent (retrieve → model → tools)
        │                              │   ↺ roll_dice / end_game
        │                              ▼
        │                   SSE: status → sources → dice? → token* → done|ended
        │                              │
        ▼                              ▼
  PostgreSQL  ◄──── save player + DM turns, rolling summaries, players
  (games, messages, game_summaries, game_players)
        │
        ▼
  Shared transcript for every player in the game (GET /games/{id}/messages)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5 / JavaScript, served by nginx (Docker) |
| Styling | CSS3 |
| API Framework | FastAPI + Uvicorn |
| LLM | Pluggable providers via LiteLLM + `langchain-litellm` (Gemini, OpenAI, Anthropic, Groq, OpenRouter, Ollama, OpenAI-compatible); keys encrypted server-side |
| Orchestration | LangGraph state graph (`retrieve → model → tools`) |
| Dice | Local `roll_dice` tool bound to the DM (`NdM+K` notation) |
| Game State | PostgreSQL 16 (`psycopg[binary]` + `psycopg_pool`): games, shared messages, rolling summaries, players |
| Embeddings | HuggingFace Sentence Transformers (CPU torch) |
| Vector Store | ChromaDB (world lore only) |
| Reranker | CrossEncoder (`sentence-transformers`) |
| Document Loaders | PDF / Markdown / Text chunking |
| Evaluation | Direct Gemini judge (1–5 rubrics, concurrent, `dm_evaluation` span in LangSmith) |
| Config | Pydantic Settings (`backend/app/core/config.py`) + `.env` for secrets/deployment |
| Deployment | Docker + Compose (Postgres, backend :8000, frontend :5000) |

---

## Project Structure

```
backend/
├── app/
│   ├── api/
│   │   ├── games.py         # Create/list/get/start/join games, shared messages
│   │   ├── chat.py          # POST /chat/ (game-scoped JSON or SSE turn)
│   │   ├── documents.py     # Lore upload / list / delete / clear
│   │   └── connections.py   # Encrypted LLM provider connections & model discovery
│   ├── core/
│   │   ├── config.py        # Settings defaults and optional env overrides
│   │   ├── db.py            # Postgres pool + schema initialization
│   │   ├── vectorstore.py   # Lore ChromaDB setup, chunking, retriever
│   │   └── tracing.py       # LangSmith configuration
│   └── services/
│       ├── games.py         # Postgres game store, summaries, turn/message helpers
│       ├── rag_chain.py     # LangGraph DM agent, opening scene, streaming, summarization
│       ├── llm.py           # Provider connections, encrypted keys, runtime model resolution
│       ├── reranker.py      # CrossEncoder reranking logic
│       ├── dice.py          # Local roll_dice tool (NdM+K parser)
│       └── evaluator.py     # Optional response evaluation
├── Dockerfile               # CPU-torch image, HF models baked in
├── requirements-docker.txt  # Frozen deps matching the tested env
└── requirements.txt
frontend/
├── css/styles.css           # Layout, game UI, progress card, chat styling
├── js/
│   ├── api.js               # Fetch + SSE wrappers (status, sources, dice, tokens, errors)
│   ├── chat.js              # Transcript rendering, progress steps, streaming bubbles, sources
│   ├── main.js              # Game lifecycle, turn flow, /roll command, stream/eval toggles
│   └── sidebar.js           # Lore upload/list/delete, games sidebar, join modal
├── index.html               # Main HTML entry point
├── Dockerfile + nginx.conf  # Static serving on :5000 (no-store for JS/CSS)
docker-compose.yml           # Postgres + backend + frontend stack, volumes, healthchecks
lore/
├── emberfall_lore.md        # Starter setting: village, factions, NPCs, hooks
└── README.md                # How to add your own lore
```

---

## How It Works

1. **Provider Connections** — Connect an LLM provider in the UI (`/connections`). API keys are encrypted server-side with Fernet and never returned to the client. Models are resolved at runtime as `<connection_id>/<model>`; a game stores its chosen model so all players share it. A `GEMINI_API_KEY` in `.env` is pre-connected automatically.

2. **Lore Ingestion** — Upload `.pdf`, `.md`, or `.txt` files via `/documents/lore/upload` (10 MB cap, 409 on duplicates, per-file delete). Files are chunked, embedded, and stored in the single lore ChromaDB collection.

3. **Game Lifecycle** — Every chat is a game created with `POST /games/` (`lobby` → `active` → `ended`). Players join with `/games/{id}/join` using a client-generated `user_id` and display name; the game's ID can be copied or discovered in the Join dialog to share with others. `POST /games/{id}/start` flips the game to `active` and generates an **opening narration** from the game title and world lore (saved as DM message `turn = 0`). All players see the same shared transcript, which survives refreshes via polling `/games/{id}/messages?after_seq=N`.

4. **Turn Execution & Memory** — `POST /chat/` requires an `active` `game_id` (409 otherwise). The LangGraph agent retrieves lore chunks for the action, reranks them with a CrossEncoder, and combines them with the latest `game_summaries` row plus the last `SHORT_TERM_TURNS` turns verbatim from Postgres. No campaign vectorstore is used.

5. **Dice (tool calls)** — When an action has a chance-based outcome (attack, check, save…), the DM must call the local `roll_dice` tool first and narrate strictly from the real result. Rolls are shown as their own progress step / compact dice note rather than mixed into the narration. Players can also roll manually with `/roll 2d6+3`.

6. **Live Progress & Streaming** — SSE events (`status → sources → dice? → token* → done|ended`) let the UI show real stages as the agent works: `Consulting the world lore...`, `The Dungeon Master is thinking...`, `Rolling the dice...`, `Narrating the outcome...`, with a spinner and elapsed timer. `POST /games/{id}/start` with `{"stream": true}` streams the opening the same way. Plain JSON is returned when `stream: false`.

7. **Persistence & Rolling Summaries** — Each turn writes the player message and DM response to `messages` with a monotonic `game_seq` and `turn`. After each turn, `maybe_summarize` folds older turns into the next `game_summaries` row once the char budget (`SUMMARY_TRIGGER_CHARS`) is exceeded; summarization failures never block play.

8. **Endgame** — When the quest reaches a true conclusion, the DM calls `end_game(reason)`, which ends the game in Postgres and emits an `ended` SSE event. Further `/chat/` calls on that game are rejected.

9. **Evaluation** — Responses can be optionally evaluated by passing `"evaluate": true` (or ticking *evaluate* in the UI). Three custom DM-appropriate metrics scored 1–5 by direct Gemini-judge calls (run concurrently) are computed: `dm_relevance`, `lore_consistency`, and `narrative_quality`. If a `reference` is provided, `context_precision` and `context_recall` are also computed. Judging is `@traceable` as `dm_evaluation` in LangSmith.

---

## Setup

### Option A — Docker (recommended)

1. Copy and fill in the environment file (never commit it):
   ```bash
   cp backend/.env.example backend/.env
   # set GEMINI_API_KEY in backend/.env (or connect a provider in the UI)
   ```

2. Build and start the stack (Postgres 16 is included and exposed locally on `5433`):
   ```bash
   docker compose up -d --build
   docker compose ps   # db, backend, frontend should be (healthy)
   ```

3. Open `http://localhost:5000`, drop `lore/emberfall_lore.md` into **World Lore**, create a game, press **Start Game**, and play.

For code-only edits on an already-built local stack, `docker compose up -d --no-build --force-recreate <service>` avoids rebuilding the heavy Python image; a full `docker compose build` is only needed when dependencies or Dockerfiles change.

### Option B — Local dev

Requires a running Postgres instance (the compose `db` service works fine on `5433`):

```bash
cd backend
uv sync
cp .env.example .env   # set GEMINI_API_KEY and DATABASE_URL
DATABASE_URL=postgresql://dm:dm@localhost:5433/dm uv run uvicorn app.main:app --reload   # :8000
```

In another terminal:
```bash
cd frontend
python -m http.server 5000   # :5000
```

### Tests

```bash
cd backend
DATABASE_URL=postgresql://dm:dm@localhost:5433/dm uv run python -m pytest tests -q
```

CI (`.github/workflows/tests.yml`) runs the same suite against a Postgres service container on `5432`.

---

## Environment Variables

`backend/.env` holds **deployment values and secrets only**. App defaults and tunables (model names, chunking, retrieval, short-term/summary memory, cache sizes, LangSmith project/endpoint) are defined once in `backend/app/core/config.py` (`Settings`); they can still be overridden by environment variables if needed.

| Variable | Description |
|---|---|
| `DATABASE_URL` | Postgres connection URL (compose sets `postgresql://dm:dm@db:5432/dm`; local `postgresql://dm:dm@localhost:5433/dm`) |
| `GEMINI_API_KEY` | Optional env fallback for Google Gemini (providers can also be connected in-app) |
| `CONNECTIONS_KEY` | Optional Fernet key for `connections.json`; otherwise a local `.connections.key` is generated |
| `LORE_DB_PERSIST_DIR` | Optional ChromaDB lore persistence path override (also where `connections.json` lives) |
| `LANGSMITH_TRACING` | Set `true` to trace every turn in LangSmith (default `false`) |
| `LANGSMITH_API_KEY` | LangSmith API key (required when tracing is on) |

---

## API Quick Reference

| Method & Path | Purpose |
|---|---|
| `POST /games/` | Create a game (`{title?, model?}` → `lobby` game) |
| `GET /games/` | List games |
| `GET /games/{game_id}` | Game detail including players and full shared transcript |
| `GET /games/{game_id}/messages?after_seq=0` | Poll new messages by sequence number |
| `POST /games/{game_id}/start` | Start game (`lobby → active`), generate opening narration; `{"stream": true}` streams SSE |
| `POST /games/{game_id}/join` | Register a player (`{user_id, display_name?}`) |
| `POST /chat/` | Player turn (`{game_id, query, evaluate?, reference?, stream?, model?, player_name?, user_id?}` → JSON or SSE; requires `active` game) |
| `POST /documents/lore/upload` | Ingest `.pdf`/`.md`/`.txt` world lore (max 10 MB) |
| `GET /documents/lore/list` | Lore files with per-file chunk counts |
| `DELETE /documents/lore/{filename}` | Remove one lore file |
| `DELETE /documents/lore/clear` | Wipe the lore collection |
| `GET /connections/` | Connected providers and available models (never returns keys) |
| `POST /connections/` | Connect a provider (`{provider, api_key?, base_url?}`), returns model list |
| `DELETE /connections/{provider_id}` | Disconnect and delete stored key |
| `GET /health` | Health check |

---

## Observability (LangSmith)

The LangGraph DM run (retrieval → rerank → dice tool calls → generation) is traced automatically — just opt in:

```bash
# backend/.env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_your_key_here
```

Restart the backend and each `/chat/` turn appears as a trace in `dungeon-master-agent`: prompt inputs, retrieved/reranked lore, rolling campaign summary, `roll_dice` tool calls with results, token usage, and latency. Leave `LANGSMITH_TRACING=false` (default) to run fully offline.

---

## Next Steps

- 🔐 **Real player identity** — currently `user_id`/`display_name` are browser-generated (`localStorage`) and sent by the client; add server-issued sessions or accounts for authenticated multiplayer.
- 🧩 **Game access control** — invite tokens/passwords for private games, host permissions, and player management.
- 🛡️ **Production hardening** — restrict CORS, rate-limit ingestion/chat, responsive sidebar, full Markdown rendering.
- ⚡ **Live dev reload** — bind-mount frontend assets and run uvicorn with `--reload` via a local compose override to skip image rebuilds entirely.
