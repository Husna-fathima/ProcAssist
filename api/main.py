import asyncio
import base64
from contextlib import asynccontextmanager
import os
import sys
from typing import Optional
import uuid

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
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
_JOB_SEMAPHORE = asyncio.Semaphore(4)


async def _run_reconcile_job(
    job_id: str,
    image_base64: str,
    mime_type: str,
    audio_bytes: Optional[bytes],
    audio_filename: str,
    follow_up_text: str,
    require_voice: bool,
) -> None:
    async with _JOB_SEMAPHORE:
        db.update_job(job_id, "processing")
        try:
            result = await reconciliation_service.reconcile(
                image_base64=image_base64,
                mime_type=mime_type,
                audio_bytes=audio_bytes,
                audio_filename=audio_filename,
                follow_up_text=follow_up_text,
                require_voice=require_voice,
            )
            db.update_job(job_id, "completed", session_id=result.session_id)
        except Exception as exc:
            db.update_job(job_id, "failed", error=str(exc))


@app.post("/api/reconcile/async", status_code=202)
async def reconcile_delivery_async_endpoint(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    audio: Optional[UploadFile] = File(None),
    follow_up_text: str = Form(""),
    require_voice: bool = Form(False),
):
    """Non-blocking reconciliation: validates uploads, returns 202 + job_id immediately."""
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

    job_id = f"JOB-{uuid.uuid4().hex[:10].upper()}"
    job = db.create_job(job_id)
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    background_tasks.add_task(
        _run_reconcile_job,
        job_id,
        image_base64,
        "image/jpeg" if mime_type == "image/jpg" else mime_type,
        audio_bytes,
        audio_filename,
        follow_up_text,
        require_voice,
    )
    return job


@app.get("/api/jobs/{job_id}")
async def get_job_status_endpoint(job_id: str):
    """Poll status of an async reconciliation job."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.post("/api/reconcile", response_model=ReconciliationResult)
async def reconcile_delivery_endpoint(
    image: UploadFile = File(...),
    audio: Optional[UploadFile] = File(None),
    follow_up_text: str = Form(""),
    require_voice: bool = Form(False),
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
            require_voice=require_voice,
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


@app.post("/api/reconcile/{session_id}/evidence", response_model=ReconciliationResult)
async def add_reconciliation_evidence_endpoint(
    session_id: str,
    audio: Optional[UploadFile] = File(None),
    follow_up_text: str = Form(""),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
):
    """Attach a late-arriving voice note or follow-up text to an existing session without re-running Vision."""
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

    if not audio_bytes and not follow_up_text.strip():
        raise HTTPException(status_code=400, detail="Provide at least an audio file or follow_up_text.")

    try:
        return await reconciliation_service.add_evidence(
            session_id=session_id,
            audio_bytes=audio_bytes,
            audio_filename=audio_filename,
            follow_up_text=follow_up_text,
            idempotency_key=idempotency_key,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except ValueError as ve:
        msg = str(ve)
        if msg.startswith(("ALREADY_COMMITTED", "SESSION_CONFLICT")):
            raise HTTPException(status_code=409, detail=msg)
        raise HTTPException(status_code=400, detail=msg)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/reconcile/{session_id}/audit")
async def get_reconciliation_audit_endpoint(session_id: str):
    """Return tamper-evident audit_logs for a reconciliation session."""
    if not db.get_reconciliation(session_id):
        raise HTTPException(status_code=404, detail="Reconciliation session not found.")
    return db.get_audit_logs(session_id)


@app.get("/api/reconcile/{session_id}/audit/verify")
async def verify_reconciliation_audit_endpoint(session_id: str):
    """Verify SHA-256 / HMAC-SHA256 hash-chain integrity for a session's audit_logs."""
    if not db.get_reconciliation(session_id):
        raise HTTPException(status_code=404, detail="Reconciliation session not found.")
    return {
        "session_id": session_id,
        "chain_valid": db.verify_audit_chain(session_id),
        "signed": bool(settings.AUDIT_SIGNING_SECRET),
    }


@app.post("/api/admin/refresh-index")
async def refresh_index_endpoint(_: None = Depends(verify_supervisor_key)):
    """Hot-reload FAISS index from disk so updated policy/price memos take effect without restart."""
    try:
        reconciliation_service.refresh_vectorstore()
        return {"status": "refreshed"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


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
        if msg.startswith(("ALREADY_COMMITTED", "SESSION_CONFLICT")):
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
