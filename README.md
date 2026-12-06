# OmniAssist AI — Cross-Modal Procurement Reconciliation Engine

An AI-powered **Delivery Note & Commercial Invoice Reconciliation Engine** designed for trade, contracting, and logistics workflows where field updates arrive asynchronously across **crooked/low-light Delivery Note photos**, **noisy, code-switched voice notes**, and **follow-up text messages**.

Instead of letting an LLM make final financial decisions, OmniAssist AI combines **parallel multimodal extraction** (`gpt-4o` Vision + `whisper-1` ASR + preloaded `FAISS` RAG) with **deterministic business rules**, **fail-safe confidence routing**, and a **1-click Supervisor Workbench** backed by an immutable SQLite audit trail.

---

## Architecture

```text
  [Delivery Note Photo] + [Voice Note (WAV/MP3)] + [Follow-up Text]
                                │
                                ▼
               ┌─────────────────────────────────┐
               │   FastAPI Async API (api/main)  │
               │   - Lifespan FAISS Preload      │
               │   - MIME/Size Validation        │
               └────────────────┬────────────────┘
                                │  asyncio.gather()
          ┌─────────────────────┼─────────────────────┐
          ▼                     ▼                     ▼
  [Vision Parser]         [Domain ASR]        [Policy & Price RAG]
  gpt-4o Structured       whisper-1 +         Preloaded FAISS +
  Outputs -> Row JSON     procurement prompt  structured SKU records
          └─────────────────────┼─────────────────────┘
                                ▼
               ┌─────────────────────────────────┐
               │  Cross-Modal Entity Linking     │
               │  - Links speech/text -> row_id  │
               │  - No-guess ambiguity guard     │
               └────────────────┬────────────────┘
                                ▼
               ┌─────────────────────────────────┐
               │  Deterministic Rules & Router   │
               │  - Exact shortage/over-delivery │
               │  - Damaged units vs. pallets    │
               │  - ±2% price variance check     │
               └────────────────┬────────────────┘
                                │
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
     [auto_approved]                    [flagged_for_review]
     Clean, verified rows               Supervisor Workbench (UI)
                                        - Inline edit / [13, 30] pills
                                        - 1-Click GRN Commit + audit_logs
                                        - Gated supplier discrepancy email
```

---

## Key Engineering Features

- **Document vs. Site Quantity Separation:** Distinguishes `ordered_qty`, `document_received_qty`, `received_qty` (site/voice-reported), and `accepted_qty`.
- **Fail-Safe Ambiguity & Missing-Evidence Guard:** Unresolved spoken quantities (`quantity_mentioned=True, received_qty=None`) or candidate ambiguities (e.g. `[13, 30]`) never fall back to the supplier's document quantity and block GRN commit (`400 UNRESOLVED_EXCEPTION`) until resolved by a supervisor.
- **Damaged Units vs. Damaged Pallets:** Deducts `damaged_units` at the item's `reconciled_unit_price` (`accepted_qty = received_qty - damaged_units`) and applies contractual pallet deductions separately (requiring an explicit policy rate and `QAR` currency).
- **Human-in-the-Loop & Audit Trail:** Enforces `X-Supervisor-Key` auth (when `SUPERVISOR_API_KEY` is configured), prevents duplicate GRN commits (`409 Conflict`), and logs every human override and GRN commit in `audit_logs`.
- **Observability:** Per-stage latency (`vision_ms`, `asr_ms`, `rag_ms`, `reconciliation_ms`), token usage, GPT-4o cost, pending human reviews, auto-approval rate, and human override rate via `GET /api/metrics`.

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
   Copy `.env.example` to `.env` and set:
   - `OPENAI_API_KEY` (required)
   - `SUPERVISOR_API_KEY` (optional; enforces `X-Supervisor-Key` on `/approve` when set)
   - `ALLOWED_ORIGINS` (optional; defaults to `http://localhost:8000,http://127.0.0.1:8000`)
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
| `POST /api/reconcile` | Submit Delivery Note image + optional voice note + optional follow-up text |
| `GET /api/reconcile` | List recent reconciliation sessions and GRN statuses |
| `GET /api/reconcile/{session_id}` | Fetch full row-level reconciliation state for a session |
| `POST /api/reconcile/{session_id}/approve` | Apply supervisor overrides, commit GRN, and optionally send gated email |
| `GET /api/reconcile/{session_id}/audit` | View immutable `audit_logs` for a session |
| `GET /api/metrics` | Live telemetry summary (deliveries, pending reviews, rates, latency, cost) |
| `GET /api/health` | Health check |

---

## Testing & Evaluation

- **Run unit & API tests:**
  ```bash
  python -m pytest -v
  ```
  *(11 tests covering price parsing, missing/unresolved evidence, fail-safe defaults, shortage & damage rules, SQLite persistence/audit logs, API validation/auth, and FAISS preload failure handling.)*

- **Run the 8-scenario evaluation (or ablation comparison):**
  ```bash
  python -m tests.eval_reconciliation
  python -m tests.eval_reconciliation --ablation
  ```
