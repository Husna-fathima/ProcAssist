import base64
from contextlib import asynccontextmanager
import os
import sys
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Add project root to sys.path for Vercel
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from api.core.config import settings
from api.models.reconciliation import ApprovalRequest, ApprovalResponse, ReconciliationResult
from api.services.db import db
from api.services.reconciliation_service import reconciliation_service
from api.services.tools import send_email

@asynccontextmanager
async def lifespan(app: FastAPI):
    reconciliation_service.preload_vectorstore()
    yield


app = FastAPI(title="OmniAssist AI", lifespan=lifespan)

# CORS configuration (restrictive by default; configurable via ALLOWED_ORIGINS)
allowed_origins = [o.strip() for o in settings.ALLOWED_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_supervisor_key(x_supervisor_key: Optional[str] = Header(default=None)):
    """Enforces X-Supervisor-Key header when SUPERVISOR_API_KEY is configured."""
    if settings.SUPERVISOR_API_KEY and x_supervisor_key != settings.SUPERVISOR_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Supervisor-Key header.")

# Mount frontend
frontend_dir = os.path.join(BASE_DIR, "frontend")
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

@app.get("/api/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/")
async def read_root():
    index_path = os.path.join(BASE_DIR, "frontend/index.html")
    return FileResponse(index_path)


MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".webm"}


@app.post("/api/reconcile", response_model=ReconciliationResult)
async def reconcile_delivery_endpoint(
    image: UploadFile = File(...),
    audio: Optional[UploadFile] = File(None),
    follow_up_text: str = Form(""),
):
    """Cross-modal Delivery Note reconciliation: Photo + optional Voice Note + optional Text."""
    mime_type = (image.content_type or "").lower()
    if mime_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type '{mime_type}'. Allowed: JPEG, PNG, WebP.",
        )

    image_bytes = await image.read()
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image must be non-empty and <= 10 MB.")

    audio_bytes = None
    audio_filename = "voice.wav"
    if audio is not None and audio.filename:
        ext = os.path.splitext(audio.filename)[1].lower()
        if ext and ext not in ALLOWED_AUDIO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported audio extension '{ext}'. Allowed: WAV, MP3, M4A, OGG, WebM.",
            )
        audio_bytes = await audio.read()
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=400, detail="Audio file must be <= 25 MB.")
        if len(audio_bytes) == 0:
            audio_bytes = None
        audio_filename = audio.filename

    try:
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        return await reconciliation_service.reconcile(
            image_base64=image_base64,
            mime_type="image/jpeg" if mime_type == "image/jpg" else mime_type,
            audio_bytes=audio_bytes,
            audio_filename=audio_filename,
            follow_up_text=follow_up_text,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/reconcile")
async def list_reconciliations_endpoint(limit: int = 20):
    """List recent delivery reconciliation sessions and GRN statuses."""
    return db.list_sessions(limit=limit)


@app.get("/api/reconcile/{session_id}", response_model=ReconciliationResult)
async def get_reconciliation_endpoint(session_id: str):
    result = db.get_reconciliation(session_id)
    if not result:
        raise HTTPException(status_code=404, detail="Reconciliation session not found.")
    return result


@app.get("/api/reconcile/{session_id}/audit")
async def get_reconciliation_audit_endpoint(session_id: str):
    """Return immutable audit_logs for a reconciliation session."""
    if not db.get_reconciliation(session_id):
        raise HTTPException(status_code=404, detail="Reconciliation session not found.")
    return db.get_audit_logs(session_id)


@app.post("/api/reconcile/{session_id}/approve", response_model=ApprovalResponse)
async def approve_reconciliation_endpoint(
    session_id: str,
    request: ApprovalRequest,
    _: None = Depends(verify_supervisor_key),
):
    """1-click Supervisor sign-off: applies overrides, commits GRN, and optionally sends gated email."""
    try:
        commit_info = db.approve_and_commit(
            session_id=session_id,
            supervisor_name=request.supervisor_name,
            overrides=request.overrides,
        )
    except ValueError as ve:
        msg = str(ve)
        if msg.startswith("ALREADY_COMMITTED"):
            raise HTTPException(status_code=409, detail=msg)
        raise HTTPException(status_code=400, detail=msg)

    if not commit_info:
        raise HTTPException(status_code=404, detail="Reconciliation session not found.")

    email_status = "not_requested"
    if request.send_supplier_email:
        if not request.supplier_email:
            email_status = "skipped_missing_recipient"
        else:
            session_data = db.get_reconciliation(session_id)
            flagged_lines = [
                (
                    f"- Row {r.row_id} ({r.description}): Ordered {r.ordered_qty}, "
                    f"Received {r.received_qty}, Damaged Units {r.damaged_units}, "
                    f"Damaged Pallets {r.damaged_pallets}"
                )
                for r in (session_data.rows if session_data else [])
                if r.status == "human_approved"
                or r.damaged_units > 0
                or r.damaged_pallets > 0
                or r.received_qty != r.ordered_qty
            ]
            body = (
                f"Discrepancy Notice for GRN {commit_info['grn_id']} (Session {session_id}):\n"
                + ("\n".join(flagged_lines) or "See attached reconciliation summary.")
            )
            email_status = send_email.invoke({
                "recipient": request.supplier_email,
                "subject": f"Delivery Discrepancy Notice - {commit_info['grn_id']}",
                "body": body,
            })

    return ApprovalResponse(
        session_id=session_id,
        grn_id=commit_info["grn_id"],
        committed_rows=commit_info["committed_rows"],
        human_overrides_applied=commit_info["human_overrides_applied"],
        email_status=email_status,
    )


@app.get("/api/metrics")
async def get_metrics_endpoint():
    """Live telemetry summary for monitoring latency, auto-approval rate, overrides, and cost."""
    return db.get_metrics_summary()
