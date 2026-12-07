# Business Voice Assistant: Project Specification

> This file is the source of truth for the project. Any AI coding agent working in this repo must read it first and follow the **Hard Rules** in Section 3 at all times.

## 1. Project Summary

A voice-first AI agent for small shopkeepers in Pakistan (kiryana / general stores). The shopkeeper speaks (or types) a command in Urdu, Roman-Urdu or mixed Urdu-English. The system:

1. Converts speech to text.
2. Understands the intent and extracts details (customer, items, quantity, unit, cash or credit).
3. Shows a plain summary and asks **"Sahi hai?"**.
4. After explicit approval, updates stock and the customer's udhaar (credit) balance.
5. Answers questions such as "Ali ka kitna udhaar hai?".

Example input: `do kilo chawal, ek dozen anday aur Ali ke khate mein likh dena`

## 2. Scope

### In scope
- Single shop, single user (the shopkeeper)
- Urdu, Roman-Urdu and mixed speech, plus a text fallback
- Intents: credit sale, cash sale, payment received, stock purchase, balance query, stock query, daily summary, undo
- Confirmation, disambiguation and undo
- Mobile-friendly web UI (Gradio) and REST API (FastAPI)
- Evaluation on a self-collected test set and a small usability study

### Out of scope
- Payment gateways, tax filing, full accounting
- Multi-shop or multi-user roles
- WhatsApp integration (future work)
- Training an ASR model from scratch
- Barcode or image recognition

## 3. Hard Rules (never violate)

1. **Nothing is written to the ledger without explicit user confirmation.** The flow is always: parse, resolve, validate, show summary, confirm, commit.
2. **The ledger is append-only.** Never UPDATE or DELETE rows in the transactions table. Corrections and undo are done by inserting a **reversal entry** that references the original.
3. **Money is stored as integers** (whole rupees, or paisa if needed). Never use floating point for money.
4. **Prices come only from the item catalogue.** The LLM must never generate or guess a price.
5. **LLM output is never trusted directly.** It must be parsed into Pydantic schemas and validated before use.
6. **Ambiguity triggers a question, not a guess.** If two customers or items match, ask the user which one.
7. **Every committed action is written to an audit log.**
8. **No secrets in code.** API keys live in `.env` (listed in `.gitignore`).
9. **Business logic does not depend on the LLM or the UI.** The database/service layer must be usable and testable without any AI or voice component.

## 4. Tech Stack

| Area | Choice |
|---|---|
| Language | Python 3.11+ |
| Database | SQLite (via SQLAlchemy or plain `sqlite3`) |
| Validation | Pydantic |
| Backend | FastAPI, Uvicorn |
| Front end | Gradio |
| Speech-to-text | faster-whisper (local), optional hosted speech API |
| LLM | Provider-agnostic wrapper with tool calling (Claude, OpenAI or Gemini); optional local model via Ollama |
| Agent orchestration | LangGraph |
| Tool interface | MCP Python SDK (custom server) |
| Fuzzy matching | RapidFuzz |
| Testing | pytest |
| Deployment | Docker; Hugging Face Spaces or Render |

The LLM must be accessed only through one wrapper module (`llm/client.py`) so the provider can be changed without touching the rest of the code.

## 5. Suggested Repository Layout

```
business-voice-assistant/
├── docs/
│   └── SPEC.md
├── src/
│   └── bva/
│       ├── db/              # schema, connection, migrations
│       ├── services/        # ledger, inventory, customers (pure business logic)
│       ├── schemas/         # Pydantic models (intents, slots, transactions)
│       ├── nlp/             # normalisation, number words, fuzzy matching
│       ├── asr/             # speech-to-text wrappers
│       ├── llm/             # provider wrapper, prompts
│       ├── agent/           # LangGraph state machine
│       ├── mcp_server/      # MCP tools exposing services
│       ├── api/             # FastAPI app and routes
│       └── ui/              # Gradio app
├── tests/
├── eval/                    # test set, annotation guideline, scoring scripts
├── data/                    # sample catalogue and synthetic ledger (no real customer data)
├── Dockerfile
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## 6. Data Model

### items
| Field | Type | Notes |
|---|---|---|
| id | integer PK | |
| name | text | canonical name, e.g. "chawal" |
| aliases | text (JSON list) | e.g. ["rice", "chaawal"] |
| unit | text | kg, dozen, packet, seer, piece, litre |
| price | integer | price per unit in rupees |
| stock | numeric | current quantity (derived from stock movements or maintained transactionally) |
| reorder_level | numeric | warn when stock falls below this |

### customers
| Field | Type | Notes |
|---|---|---|
| id | integer PK | |
| name | text | |
| aliases | text (JSON list) | spelling variants |
| phone | text, nullable | |

### transactions (append-only ledger)
| Field | Type | Notes |
|---|---|---|
| id | integer PK | |
| timestamp | datetime | UTC |
| type | text | credit_sale, cash_sale, payment_received, stock_purchase, reversal |
| customer_id | integer, nullable | null for cash sales to walk-ins and stock purchases |
| total_amount | integer | rupees; positive for the original, reversals store the negated effect |
| reverses_id | integer, nullable | set only on reversal entries |
| source_text | text | the transcript or typed text that produced it |
| confirmed_at | datetime | when the user approved |

### transaction_lines
| Field | Type | Notes |
|---|---|---|
| id | integer PK | |
| transaction_id | integer FK | |
| item_id | integer FK | |
| quantity | numeric | |
| unit_price | integer | copied from catalogue at commit time |
| line_total | integer | |

### audit_log
| Field | Type | Notes |
|---|---|---|
| id | integer PK | |
| timestamp | datetime | |
| action | text | e.g. COMMIT, UNDO, CATALOGUE_EDIT |
| details | text (JSON) | |

**Customer balance** = sum of credit sales minus payments received, including reversals. It is computed from the ledger, never stored as an editable field.

## 7. Intents and Required Slots

| Intent | Required slots | Effect |
|---|---|---|
| credit_sale | customer, items (name, quantity, unit) | stock down, customer balance up |
| cash_sale | items (customer optional) | stock down, no balance change |
| payment_received | customer, amount | customer balance down |
| stock_purchase | items (name, quantity, unit), optional cost | stock up |
| balance_query | customer | read-only answer |
| stock_query | item | read-only answer |
| daily_summary | optional date (default today) | read-only: total sales, cash, credit given, payments received |
| undo_last | none | inserts a reversal of the last non-reversed transaction |

If a required slot is missing, the agent asks a follow-up question instead of guessing.

`sale` is an internal pending state (not a user-facing intent): it becomes `credit_sale` or `cash_sale` once `payment_type` is known, and it can never create a proposal.

## 8. Agent Flow (LangGraph)

```
input (voice/text)
   → [transcribe]            (voice only)
   → [normalise]             numerals, number words, unit words, script variants
   → [parse]                 LLM tool calling → Pydantic intent + slots
   → [resolve entities]      fuzzy match customers and items; ask if ambiguous
   → [validate]              required slots, stock availability, price lookup from catalogue
   → [confirm]               show summary, wait for approve / cancel / edit
   → [commit]                write transaction + lines + audit log atomically
   → response
```

Read-only intents (queries, daily summary) skip the confirm and commit stages.

### Confirmation summary format (example)
```
Ali Raza ke khate mein:
 • Chawal  2 kg × Rs 280 = Rs 560
 • Anday   1 dozen × Rs 360 = Rs 360
Total: Rs 920 (udhaar)
Sahi hai?  [Haan]  [Nahi]
```

## 9. Text Normalisation Requirements

- Convert Urdu numerals (۰ to ۹) to digits.
- Map number words to values: ek=1, do=2, teen=3, char=4, panch=5, adha=0.5, sawa=1.25, derh=1.5, dhai=2.5, etc. Include compound forms such as "sawa do" (2.25) and "dhai kilo" (2.5 kg).
- Unify spelling variants (Roman-Urdu and Urdu script) via the alias lists.
- Map unit words: kilo/kg, dozen/darjan, packet/pack, seer, litre.
- Keep the normaliser a pure function with a thorough unit-test table.

## 10. Functional Requirements

| ID | Requirement |
|---|---|
| FR1 | Accept voice input (record or upload) and a text fallback |
| FR2 | Transcribe Urdu, Roman-Urdu and mixed Urdu-English speech |
| FR3 | Identify intent and extract items, quantities, units, customer and payment type |
| FR4 | Resolve names and items with fuzzy matching and ask when ambiguous |
| FR5 | Show a confirmation summary and commit only after explicit approval |
| FR6 | Record credit sales, cash sales, customer payments and stock purchases |
| FR7 | Update stock automatically and warn when stock is below the reorder level |
| FR8 | Answer queries: customer balance, item stock, daily summary |
| FR9 | Undo the last transaction through a reversal entry |
| FR10 | Manage the item catalogue and customer list |
| FR11 | Export a customer statement and ledger as CSV (PDF optional) |
| FR12 | Simple PIN protection (optional, low priority) |
| FR13 | Keep an audit log of every committed action |

## 11. API (FastAPI) Outline

- `POST /proposals`: body: structured transaction request (`type`, `customer_id`, `lines` or `amount`); returns a proposed transaction preview with `proposal_id` without writing to the ledger.
- `POST /proposals/{proposal_id}/confirm`: revalidate catalogue prices/stock and commit the proposal.
- `POST /proposals/{proposal_id}/cancel`: discard the proposal.
- `POST /process`: (Phase 3+) body: text or audio file; parses natural language into a proposal or answers read-only intents.
- `POST /undo`: reverse the last non-reversed transaction.
- `GET/POST /items`, `GET /items/{item_id}`, `GET /items/{item_id}/stock`
- `GET/POST /customers`, `GET /customers/{customer_id}`, `GET /customers/{customer_id}/balance`
- `GET /summary/daily`
- `GET /export/customer/{customer_id}.csv`

## 12. MCP Tools Outline

Expose the service layer, not the database directly:
`record_credit_sale`, `record_cash_sale`, `record_payment`, `record_stock_purchase`, `get_balance`, `get_stock`, `get_daily_summary`, `undo_last`, `find_customer`, `find_item`.

Write-tools must still go through the confirmation mechanism (a proposal must be confirmed before commit).

## 13. Testing Requirements

- **Ledger integrity:** history is never modified; undo creates a reversal; balances match the sum of entries; undo of an undo is handled sensibly.
- **Money:** all amounts are integers; no float arithmetic on currency.
- **Normaliser:** table-driven tests for numerals, number words and units.
- **Entity resolution:** exact match, typo, two matching customers, no match.
- **Agent:** nothing is committed without confirmation (test this explicitly).
- **API:** endpoint tests with a temporary database.

## 14. Evaluation Plan

### Dataset
- At least 300 recorded utterances, at least 8 speakers (varied gender and accent), on ordinary phones, some with background noise.
- 50 to 100 grocery items, 20 to 30 common names, all intents covered.
- Manual transcripts plus JSON annotation per utterance (intent and slots).
- A short annotation guideline defining intents, slot formats and spelling conventions.
- Small Common Voice Urdu sample as a sanity check only.
- Informed consent from speakers; no real customer identities or audio in public repos.

### Metrics
- ASR: Word Error Rate (WER) and Character Error Rate (CER).
- Agent: slot-level F1 and intent accuracy.
- End-to-end task success rate.
- Usability: System Usability Scale (SUS) with shopkeepers.

### Baselines and experiments
- Raw ASR vs ASR with shop glossary (initial prompt and post-correction).
- Rule-based parser vs LLM agent.
- Different Whisper model sizes.

## 15. Build Order (phases)

1. Database and ledger service with tests (no AI).
2. Business functions and FastAPI endpoints.
3. Text-only agent: parse, resolve, validate, confirm, commit.
4. MCP server over the services.
5. Gradio UI (text input, confirm/cancel buttons, queries).
6. Voice: faster-whisper, normaliser, glossary.
7. Evaluation scripts and experiments.
8. Docker, deployment, README, demo video.

**Minimum viable version:** text or voice input, then agent, then confirmation, then ledger update, then balance query, then undo.

## 16. Working Rules for the AI Coding Agent

- Show a short plan before making large changes and wait for approval.
- Work on one phase at a time; do not build features from later phases early.
- Write or update pytest tests with every change and run them before saying a task is done.
- Keep functions small and typed; add short docstrings.
- Do not add dependencies without saying why.
- Never commit secrets, real customer data or audio files.
- If a requirement here conflicts with a request, point out the conflict instead of silently choosing.