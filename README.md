# Business Voice Assistant (Kirana Udhaar & Inventory Ledger)

A full-stack, voice-enabled **Roman-Urdu** shopkeeper assistant for managing **Udhaar Khata** (credit ledger), cash sales, payments, stock inventory, and daily collections. Built with **FastAPI**, **Streamlit**, **SQLite**, and **Groq** (`whisper-large-v3-turbo` + `openai/gpt-oss-20b`), packaged with split Dockerfiles and per-session isolation.

---

## Key Features

- **Voice & Text Commands**: Record Roman-Urdu/Urdu audio via a custom browser `MediaRecorder` mic component (transcribed with Groq Whisper) or type commands directly.
- **Safe Rewrite & Hybrid Parsing**: Deterministic same-unit normalisation + one-call LLM rewrite with `difflib` token guardrails, paired with an agentic tool-calling parser (`run_agent`) and deterministic rules-only fallback (`parse_command_hybrid` + `rapidfuzz`).
- **One-Question-at-a-Time Clarification**: Resolves item/unit mismatches, duplicate customer names, unknown customers, and missing cash/udhaar selection step-by-step before previewing.
- **Strict Ledger Guardrails**:
  - **No unconfirmed writes**: Previews stage uncommitted proposals; ledger/customer rows are written only after explicit **Confirm**.
  - **Append-only ledger**: SQLite `BEFORE UPDATE` / `BEFORE DELETE` triggers prevent mutating or deleting `transactions`, `transaction_lines`, and `audit_log`; Undo inserts a reversal entry (`reverses_id`).
  - **Catalogue-only pricing & integer PKR**: Prices come strictly from the catalogue, and all money values are stored as integers.
- **Shopkeeper Workflows**:
  - **Voice Command** — mic/text input, linear clarification, invoice preview, confirm/cancel.
  - **Udhaar Khata** — credit-only customer balances and per-customer running ledger.
  - **Stock** — search, add items, restock, delete unused items, or archive (`is_active = 0`) items with historical transactions.
  - **Undo** — append-only reversal of the latest non-reversed transaction.
  - **Today's Collection** — PKT (UTC+5) daily cash sales + payments net of reversals, plus CSV customer statement export.
- **Per-Session Isolation**: Each visitor receives a URL-synced `?shop=<id>` session sent via `X-BVA-Session`, backed by isolated SQLite DBs and `ProposalStore`/`UndoProposalStore` instances with bounded LRU (`64`) and TTL (`3600s`) cleanup, plus a global **Authorize** scheme in Swagger `/docs`.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, MCP |
| **Frontend UI** | Streamlit, Custom HTML/JS `MediaRecorder`, `httpx` |
| **Speech-to-Text** | Groq Whisper (`whisper-large-v3-turbo`) |
| **LLM & Agent** | Groq Chat Completions (`openai/gpt-oss-20b`), deterministic rules fallback |
| **Matching & NLP** | RapidFuzz, Roman-Urdu normaliser & rule parser |
| **Database** | SQLite (WAL mode, foreign keys, append-only triggers) |
| **Deployment & Tests** | Docker (`Dockerfile`, `Dockerfile.ui`), `pytest` (276 offline tests) |

---

## Project Structure

```text
src/bva/
├── agent/        # Tool-calling agent with rules fallback (run_agent)
├── api/          # FastAPI app, routes, Pydantic schemas, SessionManager
├── asr/          # Groq Whisper transcriber, glossary builder, FakeTranscriber
├── db/           # SQLite connection helper and append-only schema/triggers
├── llm/          # Groq LLM client, prompt loader, hybrid parser, FakeLLMClient
├── mcp_server/   # MCP server & UndoProposalStore
├── nlp/          # Roman-Urdu normaliser, rule parser, RapidFuzz resolver
├── services/     # Core ledger, inventory, customers, proposals, reports
└── ui/           # Streamlit app, handlers, HTTP remote client + :memory: mirror
prompts/          # System prompt (parse_system.md)
scripts/          # run_ui.py, docker-entrypoint.sh, seed/eval scripts
tests/            # Automated pytest suite (276 tests)
Dockerfile        # FastAPI backend container
Dockerfile.ui     # Streamlit frontend container
```

---

## Environment Variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `GROQ_API_KEY` | Groq API key for Whisper transcription and LLM parsing/rewrite | — |
| `GROQ_MODEL` | Override default Groq chat model | `openai/gpt-oss-20b` |
| `BVA_DB_PATH` | SQLite database path for backend / local mode | `bva.db` (`/tmp/bva.db` in Docker) |
| `BVA_SEED_DEFAULTS` | Seed default catalogue items on startup (`true`/`1`) | `false` (`true` in `Dockerfile`) |
| `API_BASE_URL` | Backend URL for split-mode Streamlit UI (omit for local SQLite mode) | — |

---

## Running Locally

### 1. Backend (FastAPI)
```powershell
.\myenv\Scripts\uvicorn.exe bva.api.app:create_app --factory --app-dir src --host 0.0.0.0 --port 8000
```
Swagger UI is available at `http://127.0.0.1:8000/docs`.

### 2. Frontend (Streamlit)
```powershell
.\myenv\Scripts\streamlit.exe run scripts/run_ui.py
```
Set `API_BASE_URL=http://127.0.0.1:8000` to run the UI against the FastAPI backend, or leave it unset for standalone local SQLite mode.

---

## Docker (Split Architecture)

- **Backend**: [Dockerfile](Dockerfile) (`scripts/docker-entrypoint.sh`, exposes `8000`, healthcheck on `GET /docs`)
- **Frontend**: [Dockerfile.ui](Dockerfile.ui) (`streamlit run scripts/run_ui.py`, exposes `8501`)

---

## Running Tests

```powershell
.\myenv\Scripts\python.exe -m pytest -v
```
All **276** tests run offline and deterministically without requiring live network or Groq API calls.
