# Deployment Guide — Docker & Render

Follow these steps to deploy **OmniAssist AI (Cross-Modal Procurement Reconciliation Engine)** using Docker on Render or any container host.

---

## Prerequisites
1. **FAISS Index Built Locally (or during CI):**
   The `Dockerfile` copies `data/` and `chroma_db/` into `/app` and preloads `chroma_db/index.faiss` on startup via FastAPI `lifespan`. Ensure you have run:
   ```bash
   python -m api.services.ingest
   ```
   and committed/included `chroma_db/index.faiss` and `chroma_db/index.pkl`.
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
3. **Runtime:** `Docker` (uses [Dockerfile](file:///c:/Users/asus/.gemini/antigravity/scratch/OmniAssistAI/Dockerfile), which runs `uvicorn api.main:app --host 0.0.0.0 --port ${PORT}`).

---

## Step 3: Configure Environment Variables
Add the following environment variables in Render (or your container host):

| Key | Required | Description |
| :--- | :---: | :--- |
| `OPENAI_API_KEY` | Yes | `sk-...` (Used for `gpt-4o`, `whisper-1`, and `OpenAIEmbeddings`) |
| `ALLOWED_ORIGINS` | Recommended | Comma-separated origins, e.g. `https://your-app.onrender.com` |
| `SUPERVISOR_API_KEY` | Recommended | Secret key required in `X-Supervisor-Key` header for `/approve` |
| `DB_PATH` | Optional | SQLite path (defaults to `omniassist.db`; mount a persistent disk if needed) |
| `SMTP_SERVER` | Optional | e.g. `smtp.gmail.com` (for gated supplier discrepancy emails) |
| `SMTP_PORT` | Optional | e.g. `587` |
| `SMTP_USERNAME` | Optional | Sender email address |
| `SMTP_PASSWORD` | Optional | SMTP app password |

---

## Step 4: Deploy & Verify
1. Click **Create Web Service** and wait for the Docker build & startup (`faiss_preloaded` will appear in startup logs).
2. Verify health: `GET https://<your-app>.onrender.com/api/health` → `{"status": "healthy"}`.
3. Open `https://<your-app>.onrender.com/` to access the **Supervisor Reconciliation Workbench**.
4. Check live telemetry: `GET https://<your-app>.onrender.com/api/metrics`.
