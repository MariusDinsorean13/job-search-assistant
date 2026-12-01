# Job-Search Assistant — project guide

A portfolio project: an AI agent that searches the web for jobs, tracks them in Postgres,
matches them against the owner's CV, and drafts cover letters. The goal is to demonstrate
junior-developer skills in Python, APIs, databases, LLM agents and deployment.

The owner is learning as the project grows: after each step, briefly explain **what** was
built and **why**.

## Plan (~7 days)

1. **Raw agent (no frameworks).** FastAPI + Pydantic structured outputs + a hand-written
   tool-calling loop (no LangChain/LangGraph). Tools:
   - `web_search` — job search via Tavily
   - SQL — save/query jobs in Postgres
   - filesystem — read the CV, write cover letters; sandboxed to `data/`
2. **LangGraph rebuild.** Same agent as a LangGraph graph; connect an MCP server
   (GitHub or filesystem); retries, error handling; human-in-the-loop approval before
   sensitive actions (writes, DB changes).
3. **RAG + evals.** pgvector + local embeddings (fastembed) to match jobs against the CV.
   Eval script with 25–30 tricky queries measuring accuracy, failures and token cost.
4. **Ship it.** Dockerfile, deploy to Render (free tier), README with architecture diagram.

## Constraints and conventions

- **Everything must stay free:** Gemini free tier, Tavily free tier, local Postgres, Render free tier.
- **Python 3.11**, packages managed with **uv** only (`uv add`, `uv run`). No pip and no requirements.txt.
- **LLM:** Google Gemini via the `google-genai` SDK. The model name is always read from
  `GEMINI_MODEL` in `.env` and never hard-coded.
- **Secrets only in `.env`** (gitignored). Every new setting also goes in `.env.example`
  with a placeholder value. Settings are loaded through `app/config.py` (pydantic-settings).
- **Private data:** the CV and other personal files live in `data/private/` (gitignored).
  Generated cover letters go in `data/cover_letters/` (contents gitignored).
- **Filesystem sandbox:** file tools resolve every path against `DATA_DIR` and reject
  anything that escapes it (`..`, absolute paths, symlinks out).
- **SQL safety:** parameterized queries only; never format user or LLM text into SQL.
- **Typed everywhere:** Pydantic models for API requests/responses and tool arguments.
- **Git:** small, descriptive commits. **Always ask the owner before `git push`.**
- Lint with `uv run ruff check .`; test with `uv run pytest`.
- **Tests are offline and free by default:** Gemini and Tavily are replaced by fakes
  (`tests/fakes.py`). Tests that hit a real API are marked `@pytest.mark.live` and only run
  with `uv run pytest -m live`. DB tests use a throwaway schema and skip if Postgres is down.

## Two versions of the agent (kept side by side on purpose)

Both use the same tools (`app/tools/registry.py`) and the same `execute_tool`.

| | v1 `POST /chat` | v2 `POST /v2/chat` |
|---|---|---|
| Code | `app/agent/loop.py` | `app/graph/` |
| Control flow | hand-written `for` loop | LangGraph: `agent` → (`approval`) → `tools` → `agent` |
| Gemini errors | fail the request | retry 429/503 (backoff + jitter, 3x), then `GEMINI_FALLBACK_MODEL` |
| Memory | none (one request) | per `thread_id`, Postgres checkpointer |
| Sensitive tools | run immediately | pause for approval: `POST /v2/chat/{thread_id}/approve` |

**Do not change v1** (`app/agent/loop.py`, `POST /chat`). It is the baseline for comparison.

v2 rules:
- State stores the conversation as JSON dicts (`Content.model_dump(mode="json")`), never SDK
  objects, so the checkpointer can always serialize it.
- Every model tool call must be followed by a tool result in `contents` (Gemini rejects the
  thread otherwise), including skipped calls (step limit, declined approval).
- Tools that change data go in `NEEDS_APPROVAL` (`app/graph/agent.py`): currently
  `save_job`, `write_cover_letter`.

## Project structure

```
job-search-assistant/
├── app/
│   ├── main.py          # FastAPI app, lifespan (DB + checkpointer), /health, /chat
│   ├── config.py        # Settings loaded from .env (pydantic-settings)
│   ├── agent/           # v1: hand-written tool-calling loop + Pydantic schemas
│   ├── graph/           # v2: LangGraph graph, retries, memory, approval, /v2 routes
│   └── tools/           # One module per tool + registry.py (the list the agents use)
├── db/
│   └── init.sql         # Runs on first DB start (enables pgvector)
├── data/
│   ├── private/         # CV etc. (gitignored)
│   └── cover_letters/   # Generated output (gitignored)
├── tests/
├── docker-compose.yml   # Postgres + pgvector
├── pyproject.toml / uv.lock
├── .env.example         # Template for .env
└── CLAUDE.md
```

## Common commands

```bash
uv sync                                    # install dependencies
docker compose up -d                       # start Postgres
uv run uvicorn app.main:app --reload       # run the API on http://127.0.0.1:8000
uv run pytest                              # run tests
uv run ruff check .                        # lint
```
