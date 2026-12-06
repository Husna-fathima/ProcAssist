# OmniAssist AI — Demo Script (Procurement Reconciliation Workbench)

**Goal:** Deliver a crisp 2–3 minute live or recorded demo showcasing cross-modal reconciliation, no-guess ambiguity handling, deterministic financial rules, incremental evidence, and HMAC-signed human-in-the-loop GRN approval.

---

## Setup
1. Ensure the FAISS index is built:
   ```bash
   python -m api.services.ingest
   ```
2. Start the server:
   ```bash
   uvicorn api.main:app --reload
   ```
3. Open the Supervisor Workbench in your browser: **`http://localhost:8000/`** (and keep **`http://localhost:8000/docs`** open in a second tab for async/audit endpoints).
4. Have sample files ready from `procurement_phase1_dataset/`:
   - `DN-26001` (Clean delivery)
   - `DN-26002` (Ambiguous quantity `[13, 30]`)
   - `DN-26008` (Shortage + damaged units/pallets + revised price memo)

---

## Scene 1: Problem & Live Telemetry Bar (0:00 – 0:25)
- **Action:** Point to the **Live Telemetry Bar** at the top of `http://localhost:8000/`.
- **Voiceover:** *"In logistics and contracting, site teams send blurry delivery note photos, noisy voice notes, and follow-up texts asynchronously over WhatsApp. I built a Cross-Modal Procurement Reconciliation Engine with live telemetry tracking pending human reviews, auto-approval rate, override rate, latency, review turnaround time, and cost per delivery."*

---

## Scene 2: Clean Delivery — Parallel Extraction & Auto-Approval (0:25 – 0:55)
- **Action:** Upload `DN-26001.jpg` + `DN-26001_voice.wav` and click **Run Cross-Modal Reconciliation**.
- **Observation:** All 3 rows appear highlighted in **green (`auto_approved`)**, along with the Whisper transcript, RAG policy citations, and per-stage latency (`vision_ms`, `asr_ms`, `rag_ms`, `reconciliation_ms`).
- **Voiceover:** *"Vision extraction, Whisper ASR, and preloaded FAISS policy lookup run in parallel with per-service timeouts and bounded retries. Since all quantities and prices match our supplier records with high confidence, all 3 rows are auto-approved."*

---

## Scene 3: Noisy Audio, No-Guess Guard & HMAC Audit Trail (0:55 – 1:45)
- **Action:** Upload `DN-26002.jpg` + `DN-26002_voice.wav` + `DN-26002.txt` and click **Run Cross-Modal Reconciliation**.
- **Observation:**
  - Row 1 is **green (`auto_approved`)**.
  - Row 2 is **amber (`flagged_for_review`, `HIGH` priority)** with `Site / Voice` left blank (not guessed!) and clickable **`Pick 13`** / **`Pick 30`** candidate pills.
  - Clicking **1-Click Approve & Commit GRN** before picking a number is blocked (`400 UNRESOLVED_EXCEPTION`).
- **Action:** Click **`Pick 30`**, enter your Supervisor Key (if configured), and click **1-Click Approve & Commit GRN**.
- **Observation:** A `GRN-...` record is committed (protected by optimistic `version` locking against concurrent edits), and **Recent Deliveries & Audit Trail** shows the HMAC-SHA256 chained `human_override` and `commit_grn` logs.
- **Optional Swagger Demo:** Call `GET /api/reconcile/{session_id}/audit/verify` in `/docs` → returns `{"chain_valid": true, "signed": true}`.

---

## Scene 4: Shortage + Damage + Revised Price & Incremental API (1:45 – 2:30)
- **Action:** Upload `DN-26008.jpg` + `DN-26008_voice.wav` + `DN-26008.txt` (*"Use new unit price from yesterday"*).
- **Observation:** Row 2 flags multiple exceptions simultaneously: quantity shortage (`6` of `10`), `damaged_units = 1` (`accepted_qty = 5`), `damaged_pallets = 1` (`-55.00 QAR`), and the revised memo price (`2450.00` → `2390.00 QAR`).
- **Voiceover:** *"The deterministic rules engine separates damaged product units from contractual pallet deductions and verifies yesterday's supplier price memo. And in `/docs`, we also support persistent incremental sessions (`POST /api/reconcile/{session_id}/evidence` with `Idempotency-Key`) and non-blocking `202 Accepted` async jobs (`/api/reconcile/async`)."*

---

## Closing (2:30 – 2:45)
- **Voiceover:** *"Across our 8-scenario ablation benchmark, this hybrid architecture cut false auto-approvals from 25% on a naive single-prompt baseline down to 0%, with 100% exception recall and 21 automated safety and concurrency tests passing. Thanks for watching!"*
