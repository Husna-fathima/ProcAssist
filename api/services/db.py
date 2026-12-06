from contextlib import contextmanager
import hashlib
import hmac
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional
import uuid

from api.core.config import settings
from api.models.reconciliation import (
    DeliveryNoteExtraction,
    ReconciledRow,
    ReconciliationResult,
    RowOverride,
    TokenUsage,
)

PALLET_DAMAGE_DEDUCTION_QAR = 55.0


class ReconciliationDB:
    """SQLite persistence for delivery sessions, row states, ERP GRNs, and telemetry."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.DB_PATH
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    vendor_name TEXT,
                    document_number TEXT,
                    currency TEXT DEFAULT 'QAR',
                    transcript TEXT,
                    follow_up_text TEXT,
                    policy_citations TEXT,
                    extraction_json TEXT,
                    status TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reconciled_rows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    row_id INTEGER NOT NULL,
                    sku TEXT,
                    description TEXT NOT NULL,
                    ordered_qty REAL NOT NULL,
                    document_received_qty REAL,
                    received_qty REAL,
                    damaged_units REAL DEFAULT 0.0,
                    damaged_pallets REAL DEFAULT 0.0,
                    accepted_qty REAL,
                    candidate_numbers TEXT,
                    invoice_unit_price REAL,
                    policy_unit_price REAL,
                    reconciled_unit_price REAL,
                    line_total REAL,
                    visual_confidence REAL,
                    acoustic_confidence REAL,
                    overall_confidence REAL,
                    status TEXT NOT NULL,
                    flag_reasons TEXT,
                    notes TEXT,
                    human_overridden INTEGER DEFAULT 0,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS erp_grn_records (
                    grn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    supervisor_name TEXT NOT NULL,
                    committed_rows INTEGER NOT NULL,
                    total_amount REAL NOT NULL,
                    currency TEXT DEFAULT 'QAR',
                    committed_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS telemetry_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    stage_latencies_ms TEXT NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    estimated_cost_usd REAL DEFAULT 0.0,
                    auto_approved_count INTEGER DEFAULT 0,
                    flagged_count INTEGER DEFAULT 0,
                    human_override_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    row_id INTEGER,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    old_value TEXT,
                    new_value TEXT,
                    timestamp TEXT NOT NULL,
                    prev_hash TEXT,
                    entry_hash TEXT
                );

                CREATE TABLE IF NOT EXISTS evidence_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, idempotency_key)
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    session_id TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Migrate existing reconciled_rows table if upgrading from older schema
            table_info = conn.execute("PRAGMA table_info(reconciled_rows)").fetchall()
            existing_cols = {row["name"]: row for row in table_info}
            if "received_qty" in existing_cols and existing_cols["received_qty"]["notnull"] == 1:
                conn.executescript(
                    """
                    DROP TABLE IF EXISTS reconciled_rows_legacy;
                    ALTER TABLE reconciled_rows RENAME TO reconciled_rows_legacy;
                    CREATE TABLE reconciled_rows (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        row_id INTEGER NOT NULL,
                        sku TEXT,
                        description TEXT NOT NULL,
                        ordered_qty REAL NOT NULL,
                        document_received_qty REAL,
                        received_qty REAL,
                        damaged_units REAL DEFAULT 0.0,
                        damaged_pallets REAL DEFAULT 0.0,
                        accepted_qty REAL,
                        candidate_numbers TEXT,
                        invoice_unit_price REAL,
                        policy_unit_price REAL,
                        reconciled_unit_price REAL,
                        line_total REAL,
                        visual_confidence REAL,
                        acoustic_confidence REAL,
                        overall_confidence REAL,
                        status TEXT NOT NULL,
                        flag_reasons TEXT,
                        notes TEXT,
                        human_overridden INTEGER DEFAULT 0,
                        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                    );
                    DROP TABLE reconciled_rows_legacy;
                    """
                )
            else:
                migrations = {
                    "document_received_qty": "REAL",
                    "damaged_units": "REAL DEFAULT 0.0",
                    "damaged_pallets": "REAL DEFAULT 0.0",
                    "accepted_qty": "REAL",
                    "candidate_numbers": "TEXT",
                    "priority": "TEXT DEFAULT 'LOW'",
                }
                for col, col_type in migrations.items():
                    if col not in existing_cols:
                        conn.execute(f"ALTER TABLE reconciled_rows ADD COLUMN {col} {col_type}")

            audit_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(audit_logs)").fetchall()
            }
            for col in ("prev_hash", "entry_hash"):
                if col not in audit_cols:
                    conn.execute(f"ALTER TABLE audit_logs ADD COLUMN {col} TEXT")

            sess_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "extraction_json" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN extraction_json TEXT")
            if "version" not in sess_cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN version INTEGER NOT NULL DEFAULT 1")

    @staticmethod
    def _compute_audit_hash(
        prev_hash: str,
        session_id: str,
        row_id: Optional[int],
        actor: str,
        action: str,
        old_value: Optional[str],
        new_value: Optional[str],
        timestamp: str,
    ) -> str:
        payload = f"{prev_hash}|{session_id}|{row_id}|{actor}|{action}|{old_value}|{new_value}|{timestamp}"
        secret = settings.AUDIT_SIGNING_SECRET
        if secret:
            return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _append_audit_log(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        row_id: Optional[int],
        actor: str,
        action: str,
        old_value: Optional[str],
        new_value: Optional[str],
        timestamp: str,
    ) -> None:
        last = conn.execute(
            "SELECT entry_hash FROM audit_logs WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        prev_hash = (last["entry_hash"] if last and last["entry_hash"] else "GENESIS")
        entry_hash = self._compute_audit_hash(
            prev_hash, session_id, row_id, actor, action, old_value, new_value, timestamp
        )
        conn.execute(
            """
            INSERT INTO audit_logs (session_id, row_id, actor, action, old_value, new_value, timestamp, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (session_id, row_id, actor, action, old_value, new_value, timestamp, prev_hash, entry_hash),
        )

    def save_reconciliation(
        self,
        result: ReconciliationResult,
        extraction: Optional[DeliveryNoteExtraction] = None,
        expected_version: Optional[int] = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing_ext = conn.execute(
                "SELECT extraction_json, created_at, version, status FROM sessions WHERE session_id = ?",
                (result.session_id,),
            ).fetchone()
            extraction_json = (
                extraction.model_dump_json()
                if extraction is not None
                else (existing_ext["extraction_json"] if existing_ext else None)
            )
            created_at = existing_ext["created_at"] if existing_ext else now

            if expected_version is not None:
                cur = conn.execute(
                    """
                    UPDATE sessions
                    SET vendor_name = ?, document_number = ?, currency = ?, transcript = ?,
                        follow_up_text = ?, policy_citations = ?, extraction_json = ?,
                        status = ?, version = version + 1
                    WHERE session_id = ? AND version = ? AND status != 'committed'
                    """,
                    (
                        result.vendor_name,
                        result.document_number,
                        result.currency,
                        result.transcript,
                        result.follow_up_text,
                        json.dumps(result.policy_citations),
                        extraction_json,
                        result.status,
                        result.session_id,
                        expected_version,
                    ),
                )
                if cur.rowcount == 0:
                    raise ValueError(
                        f"SESSION_CONFLICT: Session '{result.session_id}' was modified or committed concurrently."
                    )
                new_version = expected_version + 1
            else:
                new_version = 1
                conn.execute(
                    """
                    INSERT OR REPLACE INTO sessions
                    (session_id, vendor_name, document_number, currency, transcript, follow_up_text, policy_citations, extraction_json, status, version, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.session_id,
                        result.vendor_name,
                        result.document_number,
                        result.currency,
                        result.transcript,
                        result.follow_up_text,
                        json.dumps(result.policy_citations),
                        extraction_json,
                        result.status,
                        new_version,
                        created_at,
                    ),
                )
            result.version = new_version
            conn.execute("DELETE FROM reconciled_rows WHERE session_id = ?", (result.session_id,))
            for row in result.rows:
                conn.execute(
                    """
                    INSERT INTO reconciled_rows (
                        session_id, row_id, sku, description, ordered_qty, document_received_qty,
                        received_qty, damaged_units, damaged_pallets, accepted_qty, candidate_numbers,
                        invoice_unit_price, policy_unit_price, reconciled_unit_price,
                        line_total, visual_confidence, acoustic_confidence, overall_confidence,
                        status, flag_reasons, notes, human_overridden
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        result.session_id,
                        row.row_id,
                        row.sku,
                        row.description,
                        row.ordered_qty,
                        row.document_received_qty,
                        row.received_qty,
                        row.damaged_units,
                        row.damaged_pallets,
                        row.accepted_qty,
                        json.dumps(row.candidate_numbers),
                        row.invoice_unit_price,
                        row.policy_unit_price,
                        row.reconciled_unit_price,
                        row.line_total,
                        row.visual_confidence,
                        row.acoustic_confidence,
                        row.overall_confidence,
                        row.status,
                        json.dumps(row.flag_reasons),
                        row.notes,
                    ),
                )
            conn.execute(
                """
                INSERT INTO telemetry_logs (
                    session_id, stage_latencies_ms, prompt_tokens, completion_tokens,
                    total_tokens, estimated_cost_usd, auto_approved_count, flagged_count,
                    human_override_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    result.session_id,
                    json.dumps(result.stage_latencies_ms),
                    result.token_usage.prompt_tokens,
                    result.token_usage.completion_tokens,
                    result.token_usage.total_tokens,
                    result.estimated_cost_usd,
                    result.auto_approved_count,
                    result.flagged_count,
                    now,
                ),
            )
        return new_version

    def has_evidence_submission(self, session_id: str, idempotency_key: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM evidence_submissions WHERE session_id = ? AND idempotency_key = ?",
                (session_id, idempotency_key),
            ).fetchone()
        return row is not None

    def record_evidence_submission(self, session_id: str, idempotency_key: str, content_hash: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO evidence_submissions (session_id, idempotency_key, content_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, idempotency_key, content_hash, now),
            )

    def get_extraction(self, session_id: str) -> Optional[DeliveryNoteExtraction]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT extraction_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row or not row["extraction_json"]:
            return None
        return DeliveryNoteExtraction.model_validate_json(row["extraction_json"])

    def get_reconciliation(self, session_id: str) -> Optional[ReconciliationResult]:
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not sess:
                return None

            row_records = conn.execute(
                "SELECT * FROM reconciled_rows WHERE session_id = ? ORDER BY row_id ASC",
                (session_id,),
            ).fetchall()

            telemetry = conn.execute(
                "SELECT * FROM telemetry_logs WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()

        rows = [
            ReconciledRow(
                row_id=r["row_id"],
                sku=r["sku"],
                description=r["description"],
                ordered_qty=r["ordered_qty"],
                document_received_qty=r["document_received_qty"],
                received_qty=r["received_qty"],
                damaged_units=r["damaged_units"] or 0.0,
                damaged_pallets=r["damaged_pallets"] or 0.0,
                accepted_qty=r["accepted_qty"],
                candidate_numbers=json.loads(r["candidate_numbers"] or "[]"),
                invoice_unit_price=r["invoice_unit_price"],
                policy_unit_price=r["policy_unit_price"],
                reconciled_unit_price=r["reconciled_unit_price"],
                line_total=r["line_total"],
                visual_confidence=r["visual_confidence"],
                acoustic_confidence=r["acoustic_confidence"],
                overall_confidence=r["overall_confidence"],
                status=r["status"],
                flag_reasons=json.loads(r["flag_reasons"] or "[]"),
                notes=r["notes"],
            )
            for r in row_records
        ]

        auto_count = sum(1 for r in rows if r.status in ("auto_approved", "human_approved"))
        flagged_count = sum(1 for r in rows if r.status == "flagged_for_review")

        return ReconciliationResult(
            session_id=sess["session_id"],
            version=sess["version"] if "version" in sess.keys() and sess["version"] is not None else 1,
            vendor_name=sess["vendor_name"],
            document_number=sess["document_number"],
            currency=sess["currency"],
            transcript=sess["transcript"],
            follow_up_text=sess["follow_up_text"],
            policy_citations=json.loads(sess["policy_citations"] or "[]"),
            rows=rows,
            auto_approved_count=auto_count,
            flagged_count=flagged_count,
            status=sess["status"],
            stage_latencies_ms=json.loads(telemetry["stage_latencies_ms"]) if telemetry else {},
            token_usage=TokenUsage(
                prompt_tokens=telemetry["prompt_tokens"] if telemetry else 0,
                completion_tokens=telemetry["completion_tokens"] if telemetry else 0,
                total_tokens=telemetry["total_tokens"] if telemetry else 0,
            ),
            estimated_cost_usd=telemetry["estimated_cost_usd"] if telemetry else 0.0,
        )

    def approve_and_commit(
        self, session_id: str, supervisor_name: str, overrides: List[RowOverride]
    ) -> Optional[Dict[str, Any]]:
        existing = self.get_reconciliation(session_id)
        if not existing:
            return None
        if existing.status == "committed":
            raise ValueError("ALREADY_COMMITTED: This reconciliation session has already been committed to GRN.")

        override_map = {o.row_id: o for o in overrides}
        override_count = 0
        total_amount = 0.0
        now = datetime.now(timezone.utc).isoformat()

        # Pre-validate all rows before mutating DB
        resolved_updates = []
        for row in existing.rows:
            ov = override_map.get(row.row_id)
            overridden = 0
            new_qty = row.received_qty
            new_price = row.reconciled_unit_price
            new_damaged_units = row.damaged_units
            new_damaged_pallets = row.damaged_pallets
            new_notes = row.notes

            if ov:
                if ov.received_qty is not None and ov.received_qty != row.received_qty:
                    if ov.received_qty < 0:
                        raise ValueError(f"INVALID_VALUE: Row {row.row_id} received_qty cannot be negative.")
                    new_qty = ov.received_qty
                    overridden = 1
                if ov.reconciled_unit_price is not None and ov.reconciled_unit_price != row.reconciled_unit_price:
                    if ov.reconciled_unit_price < 0:
                        raise ValueError(f"INVALID_VALUE: Row {row.row_id} unit price cannot be negative.")
                    new_price = ov.reconciled_unit_price
                    overridden = 1
                if ov.damaged_units is not None and ov.damaged_units != row.damaged_units:
                    if ov.damaged_units < 0:
                        raise ValueError(f"INVALID_VALUE: Row {row.row_id} damaged_units cannot be negative.")
                    new_damaged_units = ov.damaged_units
                    overridden = 1
                if ov.damaged_pallets is not None and ov.damaged_pallets != row.damaged_pallets:
                    if ov.damaged_pallets < 0:
                        raise ValueError(f"INVALID_VALUE: Row {row.row_id} damaged_pallets cannot be negative.")
                    new_damaged_pallets = ov.damaged_pallets
                    overridden = 1
                if ov.notes is not None:
                    new_notes = ov.notes
                override_count += overridden

            if new_qty is None:
                raise ValueError(
                    f"UNRESOLVED_EXCEPTION: Row {row.row_id} has unresolved quantity ambiguity {row.candidate_numbers}. "
                    "Supervisor must specify received_qty before committing GRN."
                )

            accepted_qty = round(max(0.0, new_qty - new_damaged_units), 2)
            line_total = round(
                max(
                    0.0,
                    (accepted_qty * (new_price or 0.0))
                    - (new_damaged_pallets * PALLET_DAMAGE_DEDUCTION_QAR),
                ),
                2,
            )
            total_amount += line_total
            new_status = "human_approved" if row.status == "flagged_for_review" or overridden else row.status
            resolved_updates.append((
                row, ov, overridden, new_qty, new_price, new_damaged_units,
                new_damaged_pallets, accepted_qty, line_total, new_status, new_notes,
            ))

        with self._connect() as conn:
            for (
                row, ov, overridden, new_qty, new_price, new_damaged_units,
                new_damaged_pallets, accepted_qty, line_total, new_status, new_notes,
            ) in resolved_updates:
                conn.execute(
                    """
                    UPDATE reconciled_rows
                    SET received_qty = ?, reconciled_unit_price = ?, damaged_units = ?,
                        damaged_pallets = ?, accepted_qty = ?, line_total = ?, status = ?,
                        notes = ?, human_overridden = ?
                    WHERE session_id = ? AND row_id = ?
                    """,
                    (
                        new_qty,
                        new_price,
                        new_damaged_units,
                        new_damaged_pallets,
                        accepted_qty,
                        line_total,
                        new_status,
                        new_notes,
                        overridden,
                        session_id,
                        row.row_id,
                    ),
                )
                if overridden:
                    old_val = json.dumps({
                        "received_qty": row.received_qty,
                        "reconciled_unit_price": row.reconciled_unit_price,
                        "damaged_units": row.damaged_units,
                        "damaged_pallets": row.damaged_pallets,
                    })
                    new_val = json.dumps({
                        "received_qty": new_qty,
                        "reconciled_unit_price": new_price,
                        "damaged_units": new_damaged_units,
                        "damaged_pallets": new_damaged_pallets,
                    })
                    self._append_audit_log(
                        conn, session_id, row.row_id, supervisor_name, "human_override", old_val, new_val, now
                    )

            grn_id = f"GRN-{uuid.uuid4().hex[:8].upper()}"
            conn.execute(
                """
                INSERT INTO erp_grn_records (grn_id, session_id, supervisor_name, committed_rows, total_amount, currency, committed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (grn_id, session_id, supervisor_name, len(existing.rows), round(total_amount, 2), existing.currency, now),
            )
            self._append_audit_log(
                conn, session_id, None, supervisor_name, "commit_grn", existing.status, grn_id, now
            )
            cur = conn.execute(
                "UPDATE sessions SET status = 'committed', version = version + 1 WHERE session_id = ? AND version = ? AND status != 'committed'",
                (session_id, existing.version),
            )
            if cur.rowcount == 0:
                raise ValueError(
                    f"SESSION_CONFLICT: Session '{session_id}' was modified or committed concurrently."
                )
            conn.execute(
                "UPDATE telemetry_logs SET human_override_count = ? WHERE session_id = ?",
                (override_count, session_id),
            )

        return {
            "grn_id": grn_id,
            "committed_rows": len(existing.rows),
            "human_overrides_applied": override_count,
            "total_amount": round(total_amount, 2),
        }

    def get_metrics_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_deliveries,
                    COALESCE(SUM(auto_approved_count), 0) AS total_auto_approved,
                    COALESCE(SUM(flagged_count), 0) AS total_flagged,
                    COALESCE(SUM(human_override_count), 0) AS total_overrides,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(ROUND(SUM(estimated_cost_usd), 4), 0.0) AS total_cost_usd,
                    COALESCE(ROUND(AVG(estimated_cost_usd), 4), 0.0) AS avg_cost_usd
                FROM telemetry_logs
                """
            ).fetchone()
            pending_row = conn.execute(
                "SELECT COUNT(*) AS pending_reviews FROM sessions WHERE status = 'needs_review'"
            ).fetchone()
            row_counts = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'auto_approved' THEN 1 ELSE 0 END), 0) AS auto_rows,
                    COALESCE(SUM(CASE WHEN status = 'human_approved' THEN 1 ELSE 0 END), 0) AS human_approved_rows,
                    COALESCE(SUM(CASE WHEN human_overridden = 1 THEN 1 ELSE 0 END), 0) AS overridden_rows
                FROM reconciled_rows
                """
            ).fetchone()
            latencies = conn.execute("SELECT stage_latencies_ms FROM telemetry_logs").fetchall()
            turnarounds = conn.execute(
                """
                SELECT s.created_at, g.committed_at
                FROM erp_grn_records g
                JOIN sessions s ON s.session_id = g.session_id
                """
            ).fetchall()

        total_rows = (row["total_auto_approved"] or 0) + (row["total_flagged"] or 0)
        auto_rate = round((row["total_auto_approved"] / total_rows) * 100, 1) if total_rows else 0.0
        override_rate = (
            round((row["total_overrides"] / row["total_flagged"]) * 100, 1)
            if row["total_flagged"]
            else 0.0
        )

        total_ms_list = []
        for l in latencies:
            data = json.loads(l["stage_latencies_ms"] or "{}")
            if "total_ms" in data:
                total_ms_list.append(data["total_ms"])
        avg_latency_ms = round(sum(total_ms_list) / len(total_ms_list), 1) if total_ms_list else 0.0

        review_secs = []
        for t in turnarounds:
            try:
                dt_start = datetime.fromisoformat(t["created_at"])
                dt_end = datetime.fromisoformat(t["committed_at"])
                review_secs.append(max(0.0, (dt_end - dt_start).total_seconds()))
            except Exception:
                pass
        avg_review_time_s = round(sum(review_secs) / len(review_secs), 2) if review_secs else 0.0

        return {
            "total_deliveries": row["total_deliveries"],
            "pending_human_reviews": pending_row["pending_reviews"] if pending_row else 0,
            "total_rows_processed": total_rows,
            "auto_approved_rows": row_counts["auto_rows"] if row_counts else 0,
            "human_approved_rows": row_counts["human_approved_rows"] if row_counts else 0,
            "human_overridden_rows": row_counts["overridden_rows"] if row_counts else 0,
            "auto_approval_rate_pct": auto_rate,
            "human_override_rate_pct": override_rate,
            "avg_latency_ms": avg_latency_ms,
            "avg_review_time_seconds": avg_review_time_s,
            "total_tokens": row["total_tokens"],
            "total_cost_usd": row["total_cost_usd"],
            "avg_cost_per_delivery_usd": row["avg_cost_usd"],
        }

    def list_sessions(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.vendor_name, s.document_number, s.currency,
                       s.status, s.created_at, g.grn_id, g.total_amount,
                       COALESCE(t.auto_approved_count, 0) AS auto_approved_count,
                       COALESCE(t.flagged_count, 0) AS flagged_count
                FROM sessions s
                LEFT JOIN erp_grn_records g ON s.session_id = g.session_id
                LEFT JOIN telemetry_logs t ON s.session_id = t.session_id
                ORDER BY s.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_audit_logs(self, session_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, row_id, actor, action, old_value, new_value, timestamp, prev_hash, entry_hash
                FROM audit_logs
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def verify_audit_chain(self, session_id: str) -> bool:
        """Verify SHA-256 hash-chain integrity for all audit_logs belonging to session_id."""
        logs = self.get_audit_logs(session_id)
        expected_prev = "GENESIS"
        for entry in logs:
            if not entry.get("entry_hash"):
                return False
            if entry.get("prev_hash") != expected_prev:
                return False
            recomputed = self._compute_audit_hash(
                expected_prev,
                entry["session_id"],
                entry["row_id"],
                entry["actor"],
                entry["action"],
                entry["old_value"],
                entry["new_value"],
                entry["timestamp"],
            )
            if recomputed != entry["entry_hash"]:
                return False
            expected_prev = entry["entry_hash"]
        return True

    def create_job(self, job_id: str) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, status, session_id, error, created_at, updated_at)
                VALUES (?, 'queued', NULL, NULL, ?, ?)
                """,
                (job_id, now, now),
            )
        return {"job_id": job_id, "status": "queued", "session_id": None, "error": None, "created_at": now, "updated_at": now}

    def update_job(
        self,
        job_id: str,
        status: str,
        session_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs SET status = ?, session_id = COALESCE(?, session_id), error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, session_id, error, now, job_id),
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT job_id, status, session_id, error, created_at, updated_at FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return dict(row) if row else None


db = ReconciliationDB()
