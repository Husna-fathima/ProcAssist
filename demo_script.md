# OmniAssist AI — Demo Script (Procurement Reconciliation Workbench)

**Goal:** Deliver a crisp 2–3 minute live or recorded demo showcasing cross-modal reconciliation, no-guess ambiguity handling, deterministic financial rules, and human-in-the-loop GRN approval.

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
3. Open the Supervisor Workbench in your browser: **`http://localhost:8000/`**
4. Have sample files ready from `procurement_phase1_dataset/`:
   - `DN-26001` (Clean delivery)
   - `DN-26002` (Ambiguous quantity `[13, 30]`)
   - `DN-26008` (Shortage + damaged units/pallets + revised price memo)

---

## Scene 1: Problem & Live Telemetry Bar (0:00 – 0:30)
- **Action:** Point to the **Live Telemetry Bar** at the top of `http://localhost:8000/`.
- **Voiceover:** *"In logistics and contracting, site teams send blurry delivery note photos, noisy voice notes, and follow-up texts over WhatsApp. Instead of a generic chatbot, I built a Cross-Modal Procurement Reconciliation Engine with live telemetry tracking pending human reviews, auto-approval rate, human override rate, latency, and cost per delivery."*

---

## Scene 2: Clean Delivery — Parallel Extraction & Auto-Approval (0:30 – 1:05)
- **Action:** Upload `DN-26001.jpg` + `DN-26001_voice.wav` and click **Run Cross-Modal Reconciliation**.
- **Observation:** All 3 rows appear highlighted in **green (`auto_approved`)**, along with the Whisper transcript, RAG policy citations, and per-stage latency (`vision_ms`, `asr_ms`, `rag_ms`, `reconciliation_ms`).
- **Voiceover:** *"Vision extraction, Whisper ASR, and FAISS policy lookup run in parallel via `asyncio.gather`. Since all quantities and prices match our supplier records with high confidence, all 3 rows are auto-approved."*

---

## Scene 3: Noisy Audio & No-Guess Ambiguity Guard (1:05 – 1:50)
- **Action:** Upload `DN-26002.jpg` + `DN-26002_voice.wav` + `DN-26002.txt` and click **Run Cross-Modal Reconciliation**.
- **Observation:**
  - Row 1 is **green (`auto_approved`)**.
  - Row 2 is **amber (`flagged_for_review`)** with `Site / Voice` left blank (not guessed!) and clickable **`Pick 13`** / **`Pick 30`** candidate pills.
  - Try clicking **1-Click Approve & Commit GRN** before picking a number → the backend/UI blocks the commit (`UNRESOLVED_EXCEPTION`).
- **Voiceover:** *"Here, background generator noise makes '30' vs '13' ambiguous. Instead of guessing from the supplier's delivery note, the engine preserves both candidates, leaves the received quantity null, and blocks GRN creation until a supervisor resolves it."*
- **Action:** Click **`Pick 30`**, then click **1-Click Approve & Commit GRN**.
- **Observation:** A `GRN-...` record is committed, and the **Recent Deliveries & Audit Trail** updates with both the `human_override` and `commit_grn` entries.

---

## Scene 4: Shortage + Damaged Units/Pallets + Revised Price (1:50 – 2:30)
- **Action:** Upload `DN-26008.jpg` + `DN-26008_voice.wav` + `DN-26008.txt` (*"Use new unit price from yesterday"*).
- **Observation:** Row 2 flags multiple exceptions simultaneously: quantity shortage (`6` of `10`), `damaged_units = 1` (`accepted_qty = 5`), `damaged_pallets = 1` (`-55.00 QAR`), and the revised memo price (`2450.00` → `2390.00 QAR`).
- **Voiceover:** *"The deterministic rules engine separates damaged product units from contractual pallet deductions, verifies yesterday's supplier price memo, and routes only the flagged row for 1-click sign-off and optional gated supplier email."*

---

## Closing (2:30 – 2:45)
- **Voiceover:** *"In our 8-scenario ablation benchmark, this hybrid architecture reduced false auto-approvals from 25% on a naive single-prompt baseline down to 0%, with 100% exception recall. Thanks for watching!"*
