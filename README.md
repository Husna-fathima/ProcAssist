# OmniAssist AI — Cross-Modal Procurement Reconciliation Engine

An AI-powered **Delivery Note & Commercial Invoice Reconciliation Engine** designed for trade, contracting, and logistics workflows where field updates arrive asynchronously across **crooked/low-light Delivery Note photos**, **noisy, code-switched voice notes**, and **follow-up text messages**.

Instead of letting an LLM make final financial decisions, OmniAssist AI combines **parallel multimodal extraction** (`gpt-4o` Vision + `whisper-1` ASR + preloaded `FAISS` RAG) with **deterministic business rules**, **fail-safe confidence routing**, **persistent incremental sessions**, and a **1-click Supervisor Workbench** backed by an **HMAC-SHA256 tamper-evident audit chain**.

---

## Architecture

```text
  [Delivery Note Photo] + [Voice Note (WAV/MP3)] + [Follow-up Text]
                                │
                                ▼
        ┌───────────────────────────────────────────────┐
        │         FastAPI Async API (api/main)          │
        │  - Lifespan FAISS Preload + Hot Refresh       │
        │  - Sync (/reconcile) & Async 202 (/async)     │
        │  - Incremental Evidence (/evidence + IdemKey) │
        └───────────────────────┬───────────────────────┘
                                │  asyncio.gather() + wait_for() + retries
          ┌─────────────────────┼─────────────────────┐
          ▼                     ▼                     ▼
  [Vision Parser]         [Domain ASR]        [Policy & Price RAG]
  gpt-4o Structured       whisper-1 +         Preloaded FAISS +
  Outputs -> Row JSON     fail-safe timeout   structured SKU records
          └─────────────────────┼─────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │         Cross-Modal Entity Linking            │
        │  - Links speech/text -> exact row_id          │
        │  - No-guess ambiguity & reference_ambiguous   │
        └───────────────────────┬───────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │       Deterministic Rules & Priority Router   │
        │  - Exact shortage / over-delivery checks      │
        │  - Damaged units vs. contractual pallets      │
        │  - ±2% price variance & HIGH/MEDIUM/LOW flag  │
        └───────────────────────┬───────────────────────┘
                                │
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
     [auto_approved]                    [flagged_for_review]
     Clean, verified rows               Supervisor Workbench (UI)
                                        - Inline edit / [13, 30] pills
                                        - Optimistic version lock (409)
                                        - HMAC-SHA256 audit_logs + GRN
                                        - Gated supplier discrepancy email
```

---

## Key Engineering Features

- **Document vs. Site Quantity Separation:** Distinguishes `ordered_qty`, `document_received_qty`, `received_qty` (site/voice-reported), and `accepted_qty`.
- **Fail-Safe Ambiguity & Missing-Evidence Guard:** Unresolved spoken quantities (`quantity_mentioned=True, received_qty=None`), candidate ambiguities (`[13, 30]`), or `reference_ambiguous=True` never fall back to the supplier's document quantity and block GRN commit (`400 UNRESOLVED_EXCEPTION`) until resolved by a supervisor.
- **Persistent Incremental Sessions & Idempotency:** Saved Vision extractions allow late-arriving voice notes or follow-up texts via `POST /api/reconcile/{session_id}/evidence` **without re-running Vision**, protected by `Idempotency-Key` / SHA-256 deduplication, per-session `asyncio.Lock`, and optimistic `version` locking (`409 SESSION_CONFLICT`).
- **API Resilience & Non-Blocking Jobs:** Per-service `asyncio.wait_for` timeouts, exponential-backoff retries with a shared per-request retry budget (`max=3`), graceful ASR timeout/error degradation (preserving Vision rows), and `POST /api/reconcile/async` (`202 Accepted` + `GET /api/jobs/{job_id}`).
- **Tamper-Evident Audit Chain & Security:** SQLite WAL mode, `X-Supervisor-Key` auth on `/approve` and `/api/admin/refresh-index`, `409` duplicate GRN prevention, and HMAC-SHA256 signed `audit_logs` verifiable via `GET /api/reconcile/{session_id}/audit/verify`.
- **Observability:** Per-stage latencies, token usage, GPT-4o cost, pending human reviews, auto-approval rate, human override rate, and `avg_review_time_seconds` via `GET /api/metrics`.

---

## Verified Benchmark Results (8-Scenario Synthetic Dataset)

Evaluated with `python -m tests.eval_reconciliation` (`sample_size = 8`, `prompt_version = v1.2-crossmodal-no-guess`, FAISS preloaded via FastAPI `lifespan`):

| Metric | Naive Single-Prompt Baseline | Proposed Cross-Modal Engine |
| :--- | :---: | :---: |
| **Received Qty Accuracy** | 91.7% | **100.0%** |
| **Accepted Qty Accuracy** | — | **100.0%** |
| **SKU Accuracy** | — | **90.0%** *(2 blurry SKUs in `DN-26004` flagged at `vis_conf=0.80`)* |
| **Row-Linking Accuracy** | — | **100.0%** |
| **Exception Recall** | 75.0% (`6/8`) | **100.0% (`8/8`)** |
| **Exception False-Approval Rate** | **25.0% (`2/8`)** | **0.0% (`0/8`)** |
| **Auto-Approval Precision** | 84.6% | **100.0% (`12/12`)** |
| **Exception Precision** | 85.7% | **100.0% (`8/8`)** |
| **Avg / Nearest-Rank p95 Latency** | 3,381.2 ms / 4,925.5 ms | **4,549.3 ms / 7,579.3 ms** |
| **Total GPT-4o Cost (8 cases)** | — | **\$0.10446** (~\$0.013/delivery) |

*(Note: Results are measured on the 8-scenario synthetic dataset in `procurement_phase1_dataset/` and are not a claim of production SLA performance.)*

---

## Quickstart

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Environment**
   Copy `.env.example` to `.env` and configure:
   - `OPENAI_API_KEY` (required)
   - `SUPERVISOR_API_KEY` (recommended; enforces `X-Supervisor-Key` on `/approve` and `/api/admin/refresh-index`)
   - `AUDIT_SIGNING_SECRET` (recommended; enables HMAC-SHA256 signing on `audit_logs`)
   - `ALLOWED_ORIGINS` (defaults to `http://localhost:8000,http://127.0.0.1:8000`)
   - `SMTP_SERVER`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD` (optional; for gated supplier discrepancy emails)

3. **Ingest Procurement Knowledge Base into FAISS**
   ```bash
   python -m api.services.ingest
   ```

4. **Run the Application**
   ```bash
   uvicorn api.main:app --reload
   ```
   Open **[http://localhost:8000/](http://localhost:8000/)** for the **Supervisor Reconciliation Workbench**, or **[http://localhost:8000/docs](http://localhost:8000/docs)** for interactive OpenAPI docs.

---

## API Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `POST /api/reconcile` | Submit Delivery Note image + optional voice note + optional follow-up text (`require_voice` supported) |
| `POST /api/reconcile/async` | Non-blocking upload returning `202 Accepted` + `job_id` |
| `GET /api/jobs/{job_id}` | Poll async job status (`queued` → `processing` → `completed` / `failed`) |
| `POST /api/reconcile/{session_id}/evidence` | Attach late voice/text to an existing session without re-running Vision (`Idempotency-Key` supported) |
| `GET /api/reconcile` | List recent reconciliation sessions and GRN statuses |
| `GET /api/reconcile/{session_id}` | Fetch full row-level reconciliation state (`version`, `priority`, `flag_reasons`) |
| `POST /api/reconcile/{session_id}/approve` | Apply supervisor overrides, commit GRN, and optionally send gated email (`X-Supervisor-Key`) |
| `GET /api/reconcile/{session_id}/audit` | View tamper-evident `audit_logs` for a session |
| `GET /api/reconcile/{session_id}/audit/verify` | Verify SHA-256 / HMAC-SHA256 audit hash-chain integrity |
| `POST /api/admin/refresh-index` | Hot-reload FAISS index from disk without restarting (`X-Supervisor-Key`) |
| `GET /api/metrics` | Live telemetry summary (deliveries, pending reviews, rates, latency, `avg_review_time_seconds`, cost) |
| `GET /api/health` | Health check |

---

## Testing & Evaluation

- **Run unit & API tests:**
  ```bash
  python -m pytest -v
  ```
  *(21 tests covering price parsing, missing/unresolved evidence, fail-safe defaults, shortage & damage rules, SQLite WAL + HMAC audit chain, optimistic version conflicts, duplicate idempotency, concurrent serialization, retry budget, ASR timeout fallback, incremental sessions, async jobs, and FAISS preload failure handling.)*

- **Run the 8-scenario evaluation (or ablation comparison):**
  ```bash
  python -m tests.eval_reconciliation
  python -m tests.eval_reconciliation --ablation
  ```
