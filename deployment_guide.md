# Deployment Guide — Docker & Render

Follow these steps to deploy **OmniAssist AI (Cross-Modal Procurement Reconciliation Engine)** using Docker on Render or any container host. *(You do **not** need Docker Desktop installed locally to deploy on Render—Render builds your `Dockerfile` in the cloud directly from GitHub.)*

---

## Prerequisites
1. **FAISS Index Built & Included:**
   [Dockerfile](file:///c:/Users/asus/.gemini/antigravity/scratch/OmniAssistAI/Dockerfile) copies `api/`, `frontend/`, `data/`, and `chroma_db/` into `/app` and preloads `chroma_db/index.faiss` on startup via FastAPI `lifespan`. Ensure you have run:
   ```bash
   python -m api.services.ingest
   ```
   and pushed `chroma_db/index.faiss` and `chroma_db/index.pkl` to GitHub.
2. **GitHub Repository & Render Account** ([render.com](https://render.com/)).

---

## Step 1: Push Code to GitHub
```bash
git add .
git commit -m "Deploy OmniAssist AI Procurement Reconciliation Engine"
git push origin main
```

---

## Step 2: Create Web Service on Render
1. Log in to your Render dashboard → **New +** → **Web Service**.
2. Connect your GitHub repository.
3. **Language / Runtime:** `Docker` (Render automatically uses [Dockerfile](file:///c:/Users/asus/.gemini/antigravity/scratch/OmniAssistAI/Dockerfile), which runs `uvicorn api.main:app --host 0.0.0.0 --port ${PORT}`).

---

## Step 3: Configure Environment Variables
Add the following environment variables in Render (or your container host):

| Key | Required | Description |
| :--- | :---: | :--- |
| `OPENAI_API_KEY` | Yes | `sk-...` (Used for `gpt-4o`, `whisper-1`, and `OpenAIEmbeddings`) |
| `ALLOWED_ORIGINS` | Recommended | Comma-separated origins, e.g. `https://your-app.onrender.com` |
| `SUPERVISOR_API_KEY` | Recommended | Secret key required in `X-Supervisor-Key` header for `/approve` and `/api/admin/refresh-index` |
| `AUDIT_SIGNING_SECRET` | Recommended | Secret key for HMAC-SHA256 signing of `audit_logs` |
| `DB_PATH` | Optional | SQLite path (defaults to `omniassist.db`; mount a persistent disk if needed) |
| `VISION_TIMEOUT_SECONDS` | Optional | Vision API timeout in seconds (default `20.0`) |
| `ASR_TIMEOUT_SECONDS` | Optional | Whisper ASR timeout in seconds (default `15.0`; fails safe on timeout) |
| `RECONCILIATION_TIMEOUT_SECONDS` | Optional | Stage 2 linking timeout in seconds (default `15.0`) |
| `SMTP_SERVER` / `SMTP_PORT` / `SMTP_USERNAME` / `SMTP_PASSWORD` | Optional | SMTP settings for gated supplier discrepancy emails |

---

## Step 4: Deploy & Verify
1. Under **Advanced** → set **Health Check Path:** `/api/health`.
2. Click **Create Web Service** and wait for startup (`faiss_preloaded` will appear in logs).
3. Verify endpoints:
   - `GET https://<your-app>.onrender.com/api/health` → `{"status": "healthy"}`
   - `GET https://<your-app>.onrender.com/` → **Supervisor Reconciliation Workbench**
   - `GET https://<your-app>.onrender.com/api/metrics` → Live telemetry & `avg_review_time_seconds`
   - `GET https://<your-app>.onrender.com/docs` → Interactive OpenAPI docs (including `/api/reconcile/async`, `/api/reconcile/{session_id}/evidence`, and `/api/reconcile/{session_id}/audit/verify`)
