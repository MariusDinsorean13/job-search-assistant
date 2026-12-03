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
- **Project log:** after each step, add a short entry to `docs/PROJECT_LOG.md`, in the style already
  there (built, why, measured, learned): a section after the last finished step, before "Backlog".
  Also refresh "Current status", and the backlog and interview lines if they changed. The owner
  edits this file too: read it first, and don't rewrite older entries.
- Lint with `uv run ruff check .`; test with `uv run pytest`.
- **Tests are offline and free by default:** Gemini and Tavily are replaced by fakes
  (`tests/fakes.py`). Tests that hit a real API are marked `@pytest.mark.live` and only run
  with `uv run pytest -m live`. DB tests use a throwaway schema and skip if Postgres is down.

## Two versions of the agent (kept side by side on purpose)

Both use our own tools (`app/tools/registry.py`) and the same `execute_tool`. Only v2 also
gets GitHub tools, from an MCP server.

| | v1 `POST /chat` | v2 `POST /v2/chat` |
|---|---|---|
| Code | `app/agent/loop.py` | `app/graph/` |
| Control flow | hand-written `for` loop | LangGraph: `agent` → (`approval`) → `tools` → `agent` |
| Gemini errors | fail the request | 503: retry 3x (backoff + jitter); 429: no retry; then `GEMINI_FALLBACK_MODEL` |
| Memory | none (one request) | per `thread_id`, Postgres checkpointer |
| Tools | own tools | own tools + GitHub MCP tools (`github__*`) |
| System prompt | `SYSTEM_PROMPT` in `loop.py` | `app/graph/prompt.py`: v1's prompt + GitHub rules |
| Sensitive tools | run immediately | pause for approval: `POST /v2/chat/{thread_id}/approve` |

**Do not change v1's loop** (`app/agent/loop.py`, `POST /chat`). It is the baseline for
comparison. Its tools and `SYSTEM_PROMPT` are shared with v2, so new own tools reach both.

v2 rules:
- Each Gemini model has a circuit breaker (`app/graph/circuit.py`, in memory): after a 429 or
  three 503s it is skipped for `GEMINI_CIRCUIT_COOLDOWN` seconds (or the delay a 429 asks
  for), then one trial call decides. The last model in the chain is never skipped.
- State stores the conversation as JSON dicts (`Content.model_dump(mode="json")`), never SDK
  objects, so the checkpointer can always serialize it.
- Every model tool call must be followed by a tool result in `contents` (Gemini rejects the
  thread otherwise), including skipped calls (step limit, declined approval).
- Tools that change data go in `NEEDS_APPROVAL` (`app/graph/agent.py`): currently
  `save_job`, `write_cover_letter`.
- A tool the user declined is refused without asking again until the next user message
  (`declined` in the state).
- Calls per user message are limited in code, not in the prompt: `CALL_BUDGET`
  (`search_jobs`: 3).

## Guarantees in code (step 3c)

Prefer code over prompt rules: the model can ignore a sentence, not a check.

- `search_jobs` drops social media posts and listing pages (`app/tools/postings.py`). If nothing
  is left it returns a "No relevant postings found" sentence instead of a list.
- `write_cover_letter` never overwrites (`name_2.md`) and returns the path really used. It refuses
  a letter signed with a name that isn't in the CV (`app/tools/signature.py`).
- `match_jobs` puts jobs that need much more experience than `CV_YEARS_EXPERIENCE` last
  (`app/rag/seniority.py`: a deterministic parser; free, fast, testable).
- Only prompt rules: truthful reporting, saving only on request, letters based on `read_cv`.

## Architecture (v2)

```
HTTP -> FastAPI /v2/chat (worker thread) -> LangGraph
          agent node    -> Gemini API
          approval node -> pauses for a human
          tools node    -> own tools -> Tavily, Postgres, data/
                        -> McpTool -> McpClient (sync/async bridge)
                             -> stdio -> Docker: github-mcp-server -> GitHub API
```

- The FastAPI lifespan starts the GitHub MCP server once and stops it on shutdown.
- One background asyncio task owns the MCP session (the SDK must open and close it in the same
  task). Sync graph nodes call it with `asyncio.run_coroutine_threadsafe`. Routes that run the
  graph must therefore stay plain `def`: calling `McpClient.call_tool` on the event loop
  thread would block the loop until it times out.
- No token, or Docker not running: the app starts without GitHub tools and logs a warning.
  `/health` shows `github_tools: <count loaded at startup>`.
- There is no automatic reconnect. If the server dies later, calls return `{"error": ...}`
  until the app restarts, and `/health` still shows the startup count.

## Own tools vs MCP tools

| | Own tools | MCP tools |
|---|---|---|
| Code | `app/tools/*.py` | someone else's server; we write only the adapter in `app/mcp/` |
| Schema | Pydantic args model | JSON schema sent by the server (`x-*` keys stripped) |
| Validation | Pydantic, before running | by the server |
| Name | `save_job` | `github__<tool>` |
| Runs | in our process | in a Docker container, over stdio |
| Available to | v1 and v2 | v2 only |
| Needs approval | if listed in `NEEDS_APPROVAL` | automatically, unless annotated `readOnlyHint=true` |

`McpTool` subclasses `Tool`, so the graph and `execute_tool` treat both kinds the same.

MCP rules:
- Expose only what is in `ALLOWED_TOOLS` (`app/mcp/tools.py`): each declaration costs tokens
  on every LLM call.
- Timeouts, `isError` results and crashes become `ToolError`; results are cut at
  `MAX_RESULT_CHARS`.
- Repository contents are untrusted input (prompt injection). Writes always need approval.
- The agent can read whatever the token can read, so use a token limited to public repos.
- Tests use `tests/fake_mcp.py`: no Docker, no token.
- First-time setup: `docker pull ghcr.io/github/github-mcp-server` (a first start that also
  has to download the image can exceed the 30s startup timeout).

## RAG (step 3a)

```
save_job ──▶ embed_job ──▶ jobs.embedding          index_cv ──▶ chunk_text ──▶ cv_chunks
                              │                                                  │
match_jobs (CV as the query) ─┴──── hybrid_search: vector + full-text, RRF ──────┴─ search_cv
```

- **Embeddings** (`app/rag/embeddings.py`): `paraphrase-multilingual-MiniLM-L12-v2`, 384
  dimensions (`VECTOR_SIZE`), local. It reads only 128 tokens, so use `embed_long` for text of
  unknown length. Loaded on first use, into `.cache/fastembed` (gitignored, ~240 MB).
- **Memory:** the process needs ~670 MB with the model loaded (measured on Windows). Render's
  free tier has 512 MB: solve this in step 4.
- **After changing the CV**, run `uv run python -m app.rag.index_cv`. Nothing detects a stale index.
- **Schema:** `init_db` runs idempotent migrations on startup. `search_text` columns are generated
  by Postgres; never write to them. Changing `VECTOR_SIZE` needs a real migration.
- **Full text** uses the `simple` config (no stemming: Romanian and English). Stop words are
  removed from the query in `app/rag/search.py`.
- **Scores:** RRF only orders results of one search. Cosine similarity of a job to this CV was
  0.30-0.52 for fitting jobs and 0.21 or less for unrelated fields (10 sample jobs). It does not
  measure seniority.
- **Tests** use a fake embedding model (`tests/conftest.py`); `-m live` uses the real one.

Token cost of one cover-letter request (`uv run python -m app.rag.token_report 3`,
gemini-3.5-flash-lite, average of 3 runs, 2026-12-02):

| | total tokens | steps |
|---|---|---|
| before: `read_cv`, no RAG tools | 5,632 | 3 |
| after, first prompt (model searched twice, once also `read_cv`) | 11,169 | 4-5 |
| after, "call search_cv once" | 6,938 (+23%) | 3 |

**RAG does not save tokens with the current CV.** The CV is only ~430 tokens as a tool result and
`search_cv` returns ~365, while the two new tools and prompt rules add 519 tokens to every step.
Estimated break-even for this request: a CV of about 1,150 tokens (~2.7x the current one). What
RAG adds today is `match_jobs`, not cheaper letters. Cover letters therefore use `read_cv`
(step 3c); `token_report` keeps fixed copies of both old prompts.

## Evals (step 3b)

`uv run python -m evals.run [--only <id|category>] [--repeat N] [--resume <report.json>]`.
Real Gemini (free daily quota: a full 3x run needs about 330 calls), recorded Tavily and GitHub,
fictional CV, separate `<db>_eval` database.

- Cases: `evals/cases.yaml`. Checks are plain code (`evals/checks.py`). Changing a case or fixture
  changes the fingerprint: results before and after are then not comparable.
- `--resume` refuses to continue if the code, model or cases changed. Don't commit during a run.
- `error` (Gemini API) and `timeout` (120 s) are not judged, `fail` is the agent's fault.
- Read the passes too: a case can pass without testing anything.
- `uv run python -m evals.compare <before.json> <after.json>` re-scores both runs offline with
  today's checks and compares them. Decide on corrections before seeing the new results.

## Project structure

```
job-search-assistant/
├── app/
│   ├── main.py          # FastAPI app, lifespan (DB + checkpointer), /health, /chat
│   ├── config.py        # Settings loaded from .env (pydantic-settings)
│   ├── agent/           # v1: hand-written tool-calling loop + Pydantic schemas
│   ├── graph/           # v2: LangGraph graph, retries, memory, approval, /v2 routes
│   ├── mcp/             # MCP client (GitHub server) and MCP tool -> Tool adapter
│   ├── rag/             # Embeddings, chunking, hybrid search, index_cv, token_report
│   └── tools/           # One module per tool + registry.py (the list the agents use)
├── db/
│   └── init.sql         # Runs on first DB start (enables pgvector)
├── data/
│   ├── private/         # CV etc. (gitignored)
│   └── cover_letters/   # Generated output (gitignored)
├── evals/               # Eval suite for v2: cases, recorded fixtures, runner
├── reports/             # Eval results
├── docs/PROJECT_LOG.md  # What was built, measured and learned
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
uv run python -m app.rag.index_cv          # (re)index the CV after changing it
uv run pytest                              # run tests
uv run ruff check .                        # lint
```
