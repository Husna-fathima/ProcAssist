import os
import tempfile
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from api.models.reconciliation import (
    CrossModalPlan,
    DeliveryNoteExtraction,
    ExtractedLineItem,
    ReconciledRow,
    ReconciliationResult,
    RowOverride,
    TokenUsage,
    VoiceMutation,
)
from api.services.db import ReconciliationDB
from api.services.reconciliation_service import (
    apply_reconciliation_rules,
    parse_policy_prices,
)


def test_parse_policy_prices():
    sample = """
    SKU-CP-22 | Copper Pipe 22mm | 145.00 | 138.00
    | SKU-STL-16 | Steel Rebar 16mm | Ton | 2,450.00 | 2,390.00 |
    | Memo Date: 2026-12-05 | Note | 2026 |
    """
    prices = parse_policy_prices(sample)
    assert prices["SKU-CP-22"] == 138.00
    assert prices["SKU-STL-16"] == 2390.00
    assert len(prices) == 2


def test_missing_evidence_never_auto_approves():
    extraction = DeliveryNoteExtraction(
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                ordered_qty=20, document_received_qty=None,
                unit_price=42.50, visual_confidence=0.95,
            )
        ],
    )
    plan = CrossModalPlan(approve_unmentioned_rows=True, mutations=[])
    rows = apply_reconciliation_rules(extraction, plan, {"SKU-PVC-110": 42.50}, global_acoustic_confidence=None)
    assert rows[0].status == "flagged_for_review"
    assert rows[0].acoustic_confidence is None
    assert rows[0].overall_confidence == 0.95
    assert any("Missing delivered quantity" in r for r in rows[0].flag_reasons)


def test_unresolved_voice_quantity_high_confidence_never_falls_back():
    extraction = DeliveryNoteExtraction(
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-CP-22", description="Copper Pipe",
                ordered_qty=50, document_received_qty=30,
                unit_price=138.00, visual_confidence=0.95,
            )
        ],
    )
    # High acoustic_confidence (0.90) and no candidate_numbers, yet quantity_mentioned=True & received_qty=None
    plan = CrossModalPlan(
        approve_unmentioned_rows=True,
        mutations=[
            VoiceMutation(
                row_id=1,
                sku="SKU-CP-22",
                quantity_mentioned=True,
                received_qty=None,
                candidate_numbers=[],
                acoustic_confidence=0.90,
                reasoning="Speaker said 'we received...' but number was unintelligible",
            )
        ],
    )
    rows = apply_reconciliation_rules(extraction, plan, {"SKU-CP-22": 138.00}, global_acoustic_confidence=0.90)
    assert rows[0].status == "flagged_for_review"
    assert rows[0].received_qty is None
    assert rows[0].accepted_qty is None
    assert rows[0].line_total is None
    assert any("Unresolved site-reported quantity" in r for r in rows[0].flag_reasons)


def test_damage_only_mutation_retains_document_quantity():
    extraction = DeliveryNoteExtraction(
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-TILE-01", description="Ceramic Tile Box",
                ordered_qty=20, document_received_qty=20,
                unit_price=100.00, visual_confidence=0.95,
            )
        ],
    )
    # Damage-only update: quantity_mentioned=False, received_qty=None -> retains doc_qty=20
    plan = CrossModalPlan(
        approve_unmentioned_rows=True,
        mutations=[
            VoiceMutation(
                row_id=1,
                sku="SKU-TILE-01",
                quantity_mentioned=False,
                received_qty=None,
                damaged_units=4,
                acoustic_confidence=0.95,
                reasoning="Reported 4 damaged boxes without changing delivered count",
            )
        ],
    )
    rows = apply_reconciliation_rules(extraction, plan, {"SKU-TILE-01": 100.00}, global_acoustic_confidence=0.95)
    assert rows[0].status == "flagged_for_review"
    assert rows[0].received_qty == 20
    assert rows[0].accepted_qty == 16
    assert rows[0].line_total == 1600.00


def test_fail_safe_default_blocks_unconfirmed_auto_approval():
    extraction = DeliveryNoteExtraction(
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                ordered_qty=20, document_received_qty=20,
                unit_price=42.50, visual_confidence=0.98,
            )
        ],
    )
    # Default CrossModalPlan() has approve_unmentioned_rows=False
    plan = CrossModalPlan()
    assert plan.approve_unmentioned_rows is False
    rows = apply_reconciliation_rules(extraction, plan, {"SKU-PVC-110": 42.50}, global_acoustic_confidence=None)
    assert rows[0].status == "flagged_for_review"
    assert any("Unconfirmed row" in r for r in rows[0].flag_reasons)


def test_small_shortage_5_percent_is_flagged():
    extraction = DeliveryNoteExtraction(
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-CEM-50", description="Portland Cement",
                ordered_qty=100, document_received_qty=95,
                unit_price=14.00, visual_confidence=0.96,
            )
        ],
    )
    plan = CrossModalPlan(
        approve_unmentioned_rows=True,
        mutations=[
            VoiceMutation(
                row_id=1, sku="SKU-CEM-50", quantity_mentioned=True,
                received_qty=95, acoustic_confidence=0.95,
                reasoning="Received 95 bags out of 100",
            )
        ],
    )
    rows = apply_reconciliation_rules(extraction, plan, {"SKU-CEM-50": 14.00}, global_acoustic_confidence=0.95)
    assert rows[0].status == "flagged_for_review"
    assert any("Shortage (5.0%)" in r for r in rows[0].flag_reasons)


def test_edge_case_guards_price_pallet_damage_and_mutations():
    extraction = DeliveryNoteExtraction(
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-UNKNOWN", description="Special Valve",
                ordered_qty=10, document_received_qty=10,
                unit_price=88.00, visual_confidence=0.95,
            )
        ],
    )
    plan = CrossModalPlan(
        approve_unmentioned_rows=True,
        global_apply_revised_price=True,
        mutations=[
            VoiceMutation(
                row_id=1, sku="SKU-WRONG", damaged_units=12, damaged_pallets=1,
                acoustic_confidence=0.95, reasoning="First mutation",
            ),
            VoiceMutation(
                row_id=1, sku="SKU-WRONG", damaged_units=12, damaged_pallets=1,
                acoustic_confidence=0.95, reasoning="Duplicate mutation",
            ),
            VoiceMutation(
                row_id=99, sku="SKU-GHOST",
                acoustic_confidence=0.95, reasoning="Nonexistent row reference",
            ),
        ],
    )
    rows = apply_reconciliation_rules(
        extraction, plan, policy_prices={}, global_acoustic_confidence=0.95, pallet_deduction_qar=None
    )
    # Row 1 + synthetic unmatched Row 99
    assert len(rows) == 2
    r1 = rows[0]
    assert r1.status == "flagged_for_review"
    assert r1.line_total is None  # pallet_deduction_qar=None prevents unverified financial calculation
    assert any("Duplicate voice/text mutations" in f for f in r1.flag_reasons)
    assert any("SKU mismatch" in f for f in r1.flag_reasons)
    assert any("Invalid damage" in f for f in r1.flag_reasons)
    assert any("contractual pallet deduction policy is unavailable" in f for f in r1.flag_reasons)
    assert any("Revised price requested, but no valid policy/memo price" in f for f in r1.flag_reasons)

    r99 = rows[1]
    assert r99.row_id == 99
    assert r99.status == "flagged_for_review"
    assert any("nonexistent row_id 99" in f for f in r99.flag_reasons)


def test_cross_modal_rules_and_confidence_routing():
    extraction = DeliveryNoteExtraction(
        vendor_name="Al-Jazeera Building Materials WLL",
        document_number="DN-8821",
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                ordered_qty=20, document_received_qty=20,
                unit_price=42.50, visual_confidence=0.95,
            ),
            ExtractedLineItem(
                row_id=2, sku="SKU-TILE-01", description="Ceramic Tile Box",
                ordered_qty=10, document_received_qty=10,
                unit_price=100.00, visual_confidence=0.94,
            ),
            ExtractedLineItem(
                row_id=4, sku="SKU-CP-22", description="Copper Pipe 22mm",
                ordered_qty=50, document_received_qty=30,
                unit_price=145.00, visual_confidence=0.92,
            ),
            ExtractedLineItem(
                row_id=5, sku="SKU-CEM-50", description="Portland Cement",
                ordered_qty=10, document_received_qty=10,
                unit_price=14.00, visual_confidence=0.70,  # blurry
            ),
        ],
    )
    plan = CrossModalPlan(
        approve_unmentioned_rows=True,
        global_apply_revised_price=True,
        mutations=[
            VoiceMutation(
                row_id=2,
                sku="SKU-TILE-01",
                received_qty=10,
                damaged_units=4,
                damaged_pallets=1,
                acoustic_confidence=0.95,
                reasoning="4 damaged tile boxes and 1 damaged pallet reported",
            ),
            VoiceMutation(
                row_id=4,
                sku="SKU-CP-22",
                received_qty=None,  # Must NOT guess when ambiguous
                candidate_numbers=[13, 30],
                acoustic_confidence=0.65,
                reasoning="Spoken quantity ambiguous between 13 and 30",
            ),
        ],
    )
    policy_prices = {
        "SKU-PVC-110": 42.50,
        "SKU-TILE-01": 100.00,
        "SKU-CP-22": 138.00,
        "SKU-CEM-50": 14.00,
    }

    rows = apply_reconciliation_rules(extraction, plan, policy_prices, global_acoustic_confidence=0.95)

    # Row 1: clean auto-approved
    assert rows[0].status == "auto_approved"
    assert rows[0].accepted_qty == 20
    assert rows[0].line_total == 850.00

    # Row 2: damaged_units deducted at unit price (6 * 100 = 600) minus 1 pallet (55) = 545.00
    assert rows[1].status == "flagged_for_review"
    assert rows[1].accepted_qty == 6.0
    assert rows[1].line_total == 545.00
    assert any("Damaged units" in r for r in rows[1].flag_reasons)
    assert any("Damaged pallets" in r for r in rows[1].flag_reasons)

    # Row 4: ambiguous quantity preserved as null, candidates preserved, flagged
    assert rows[2].status == "flagged_for_review"
    assert rows[2].received_qty is None
    assert rows[2].accepted_qty is None
    assert rows[2].line_total is None
    assert rows[2].candidate_numbers == [13, 30]
    assert rows[2].reconciled_unit_price == 138.00
    assert any("Unresolved acoustic quantity ambiguity" in r for r in rows[2].flag_reasons)

    # Row 5: blurry document flagged
    assert rows[3].status == "flagged_for_review"
    assert any("Low visual OCR confidence" in r for r in rows[3].flag_reasons)


def test_db_persistence_approval_and_metrics():
    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = ReconciliationDB(db_path=os.path.join(tmpdir, "test.db"))
        result = ReconciliationResult(
            session_id="REC-TEST001",
            vendor_name="Al-Jazeera",
            document_number="DN-100",
            currency="QAR",
            rows=[
                ReconciledRow(
                    row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                    ordered_qty=10, document_received_qty=10, received_qty=10,
                    accepted_qty=10, invoice_unit_price=42.5,
                    reconciled_unit_price=42.5, line_total=425.0, status="auto_approved",
                ),
                ReconciledRow(
                    row_id=2, sku="SKU-CP-22", description="Copper Pipe",
                    ordered_qty=50, document_received_qty=30, received_qty=None,
                    damaged_units=2, damaged_pallets=1,
                    candidate_numbers=[13, 30],
                    invoice_unit_price=145.0, policy_unit_price=138.0,
                    reconciled_unit_price=138.0, line_total=None,
                    status="flagged_for_review",
                    flag_reasons=["Unresolved acoustic quantity ambiguity [13, 30]"],
                ),
            ],
            auto_approved_count=1,
            flagged_count=1,
            status="needs_review",
            stage_latencies_ms={"total_ms": 1850.0},
            token_usage=TokenUsage(prompt_tokens=500, completion_tokens=200, total_tokens=700),
            estimated_cost_usd=0.00325,
        )
        test_db.save_reconciliation(result)

        fetched = test_db.get_reconciliation("REC-TEST001")
        assert fetched is not None
        assert len(fetched.rows) == 2
        assert fetched.rows[1].candidate_numbers == [13, 30]
        assert fetched.rows[1].received_qty is None

        # Blocking commit when unresolved received_qty is None
        import pytest
        with pytest.raises(ValueError, match="UNRESOLVED_EXCEPTION"):
            test_db.approve_and_commit("REC-TEST001", "Tariq", [])

        # Supervisor resolves ambiguity to 30 units
        commit = test_db.approve_and_commit(
            "REC-TEST001", "Tariq", [RowOverride(row_id=2, received_qty=30)]
        )
        assert commit is not None
        assert commit["committed_rows"] == 2
        assert commit["human_overrides_applied"] == 1
        # Row 1: 425.0 + Row 2: (30 - 2) * 138.0 - 55.0 = 3809.0 -> total 4234.0
        assert commit["total_amount"] == 4234.0

        # Prevent duplicate GRN commit
        with pytest.raises(ValueError, match="ALREADY_COMMITTED"):
            test_db.approve_and_commit("REC-TEST001", "Tariq", [])

        metrics = test_db.get_metrics_summary()
        assert metrics["total_deliveries"] == 1
        assert metrics["pending_human_reviews"] == 0
        assert metrics["auto_approved_rows"] == 1
        assert metrics["human_approved_rows"] == 1
        assert metrics["human_overridden_rows"] == 1
        assert metrics["auto_approval_rate_pct"] == 50.0
        assert metrics["human_override_rate_pct"] == 100.0


def test_api_reconcile_and_metrics_endpoints():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")
    from api.main import app

    client = TestClient(app)
    mock_result = ReconciliationResult(
        session_id="REC-API001",
        vendor_name="Al-Jazeera",
        document_number="DN-202",
        currency="QAR",
        rows=[
            ReconciledRow(
                row_id=1, description="Copper Pipe", ordered_qty=50,
                document_received_qty=30, received_qty=30, accepted_qty=30,
                invoice_unit_price=138.0, reconciled_unit_price=138.0,
                line_total=4140.0, status="flagged_for_review", flag_reasons=["Major shortage"],
            )
        ],
        auto_approved_count=0,
        flagged_count=1,
        status="needs_review",
        stage_latencies_ms={"total_ms": 1200.0},
    )

    with patch(
        "api.services.reconciliation_service.reconciliation_service.reconcile",
        new=AsyncMock(return_value=mock_result),
    ):
        resp = client.post(
            "/api/reconcile",
            files={"image": ("dn.jpg", b"fake-image-bytes", "image/jpeg")},
            data={"follow_up_text": "use new unit price"},
        )
    assert resp.status_code == 200
    assert resp.json()["session_id"] == "REC-API001"

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    assert "total_deliveries" in metrics_resp.json()
    assert "pending_human_reviews" in metrics_resp.json()

    # Invalid image MIME type should return 400
    bad_resp = client.post(
        "/api/reconcile",
        files={"image": ("bad.txt", b"not-an-image", "text/plain")},
    )
    assert bad_resp.status_code == 400

    # History & audit endpoints
    hist_resp = client.get("/api/reconcile")
    assert hist_resp.status_code == 200
    assert isinstance(hist_resp.json(), list)

    # Supervisor API key enforcement
    from api.core.config import settings
    prev_key = settings.SUPERVISOR_API_KEY
    settings.SUPERVISOR_API_KEY = "secret-key-123"
    try:
        unauth = client.post(
            "/api/reconcile/REC-DOES-NOT-EXIST/approve",
            json={"supervisor_name": "Tariq", "overrides": []},
        )
        assert unauth.status_code == 401
    finally:
        settings.SUPERVISOR_API_KEY = prev_key


def test_preload_vectorstore_fails_explicitly_on_missing_index():
    import pytest
    from api.core.config import settings
    from api.services.reconciliation_service import ReconciliationService

    svc = ReconciliationService()
    prev_dir = settings.CHROMA_DB_DIR
    settings.CHROMA_DB_DIR = os.path.join(os.path.dirname(__file__), "nonexistent_faiss_dir")
    try:
        with pytest.raises(RuntimeError, match="FAISS index not found"):
            svc.preload_vectorstore()
    finally:
        settings.CHROMA_DB_DIR = prev_dir


def test_asr_timeout_preserves_vision_and_blocks_auto_approval():
    import asyncio
    from api.core.config import settings
    from api.services.reconciliation_service import ReconciliationService

    svc = ReconciliationService()
    mock_extraction = DeliveryNoteExtraction(
        vendor_name="Al-Jazeera",
        document_number="DN-TIMEOUT",
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                ordered_qty=20, document_received_qty=20,
                unit_price=42.50, visual_confidence=0.96,
            ),
            ExtractedLineItem(
                row_id=2, sku="SKU-CEM-50", description="Portland Cement",
                ordered_qty=50, document_received_qty=50,
                unit_price=14.00, visual_confidence=0.96,
            ),
        ],
    )

    async def slow_asr(_buf):
        await asyncio.sleep(0.5)
        return "never reached", 0.9

    prev_timeout = settings.ASR_TIMEOUT_SECONDS
    settings.ASR_TIMEOUT_SECONDS = 0.05
    try:
        with patch.object(
            svc, "_extract_delivery_note", new=AsyncMock(return_value=(mock_extraction, TokenUsage()))
        ), patch.object(
            svc, "_retrieve_policy_context", new=AsyncMock(return_value=("", []))
        ), patch(
            "api.services.reconciliation_service.voice_service.atranscribe_audio",
            new=slow_asr,
        ), patch(
            "api.services.reconciliation_service.db.save_reconciliation"
        ):
            result = asyncio.run(
                svc.reconcile(
                    image_base64="ZmFrZQ==",
                    mime_type="image/jpeg",
                    audio_bytes=b"fake-wav",
                    audio_filename="slow.wav",
                    follow_up_text="",
                )
            )
    finally:
        settings.ASR_TIMEOUT_SECONDS = prev_timeout

    assert len(result.rows) == 2
    assert result.auto_approved_count == 0
    assert result.flagged_count == 2
    assert result.status == "needs_review"
    assert "[ASR TIMEOUT]" in (result.transcript or "")
    for row in result.rows:
        assert row.status == "flagged_for_review"
        assert any("Voice transcription timed out" in r for r in row.flag_reasons)


def test_call_with_retry_recovers_from_transient_error():
    import asyncio
    import httpx
    from openai import APIConnectionError
    from api.services.reconciliation_service import _call_with_retry

    attempts = {"count": 0}

    async def flaky_call():
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
        return "recovered"

    result = asyncio.run(_call_with_retry(flaky_call, max_retries=2, base_delay=0.01))
    assert result == "recovered"
    assert attempts["count"] == 2


def test_reference_ambiguous_sets_high_priority():
    extraction = DeliveryNoteExtraction(
        currency="QAR",
        items=[
            ExtractedLineItem(
                row_id=1, sku="SKU-CP-22", description="Copper Pipe 22mm",
                ordered_qty=20, document_received_qty=20,
                unit_price=138.00, visual_confidence=0.95,
            )
        ],
    )
    plan = CrossModalPlan(
        approve_unmentioned_rows=True,
        mutations=[
            VoiceMutation(
                row_id=1, sku="SKU-CP-22", reference_ambiguous=True,
                acoustic_confidence=0.95, reasoning="Multiple copper pipe rows exist",
            )
        ],
    )
    rows = apply_reconciliation_rules(extraction, plan, {"SKU-CP-22": 138.00}, global_acoustic_confidence=0.95)
    assert rows[0].status == "flagged_for_review"
    assert rows[0].priority == "HIGH"
    assert any("Ambiguous item reference" in r for r in rows[0].flag_reasons)


def test_audit_hash_chain_detects_tampering_and_tracks_review_time():
    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = ReconciliationDB(db_path=os.path.join(tmpdir, "chain.db"))
        result = ReconciliationResult(
            session_id="REC-CHAIN01",
            vendor_name="Al-Jazeera",
            document_number="DN-300",
            currency="QAR",
            rows=[
                ReconciledRow(
                    row_id=1, sku="SKU-CP-22", description="Copper Pipe",
                    ordered_qty=50, document_received_qty=30, received_qty=30,
                    accepted_qty=30, invoice_unit_price=138.0, reconciled_unit_price=138.0,
                    line_total=4140.0, status="flagged_for_review", flag_reasons=["Shortage"],
                )
            ],
            auto_approved_count=0,
            flagged_count=1,
            status="needs_review",
            stage_latencies_ms={"total_ms": 1500.0},
        )
        test_db.save_reconciliation(result)
        test_db.approve_and_commit("REC-CHAIN01", "Tariq", [RowOverride(row_id=1, received_qty=35)])

        assert test_db.verify_audit_chain("REC-CHAIN01") is True
        metrics = test_db.get_metrics_summary()
        assert "avg_review_time_seconds" in metrics
        assert metrics["avg_review_time_seconds"] >= 0.0

        # Tamper with an audit log record and confirm chain verification fails
        with test_db._connect() as conn:
            conn.execute("UPDATE audit_logs SET actor = 'Mallory' WHERE session_id = 'REC-CHAIN01' AND action = 'commit_grn'")
        assert test_db.verify_audit_chain("REC-CHAIN01") is False


def test_incremental_evidence_updates_session_without_rerunning_vision():
    import asyncio
    import pytest
    from api.services.reconciliation_service import ReconciliationService

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_db = ReconciliationDB(db_path=os.path.join(tmpdir, "inc.db"))
        svc = ReconciliationService()
        mock_extraction = DeliveryNoteExtraction(
            vendor_name="Al-Jazeera",
            document_number="DN-INC-01",
            currency="QAR",
            items=[
                ExtractedLineItem(
                    row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                    ordered_qty=20, document_received_qty=20,
                    unit_price=42.50, visual_confidence=0.96,
                ),
            ],
        )

        vision_mock = AsyncMock(return_value=(mock_extraction, TokenUsage()))
        rag_mock = AsyncMock(return_value=("", []))
        link_mock = AsyncMock(
            return_value=(CrossModalPlan(approve_unmentioned_rows=True, mutations=[]), TokenUsage())
        )

        with patch("api.services.reconciliation_service.db", temp_db), patch.object(
            svc, "_extract_delivery_note", new=vision_mock
        ), patch.object(
            svc, "_retrieve_policy_context", new=rag_mock
        ):
            # Step 1: Photo only -> fail-safe flags unconfirmed row
            initial = asyncio.run(svc.reconcile(image_base64="ZmFrZQ==", mime_type="image/jpeg"))
            assert initial.status == "needs_review"
            assert initial.auto_approved_count == 0
            assert vision_mock.call_count == 1

            # Step 2: Late follow-up text attached -> re-reconciles WITHOUT re-running Vision
            with patch.object(svc, "_link_and_disambiguate", new=link_mock):
                updated = asyncio.run(
                    svc.add_evidence(initial.session_id, follow_up_text="Approve all items")
                )
            assert updated.session_id == initial.session_id
            assert updated.status == "completed"
            assert updated.auto_approved_count == 1
            assert vision_mock.call_count == 1  # Vision was NOT called again
            assert updated.stage_latencies_ms.get("vision_ms") == 0.0

            # Step 3: Commit GRN, then adding evidence must raise ALREADY_COMMITTED
            temp_db.approve_and_commit(initial.session_id, "Tariq", [])
            with pytest.raises(ValueError, match="ALREADY_COMMITTED"):
                asyncio.run(svc.add_evidence(initial.session_id, follow_up_text="Late edit"))


def test_optimistic_version_conflict_and_awaiting_evidence_state():
    import asyncio
    import pytest
    from api.services.reconciliation_service import ReconciliationService

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_db = ReconciliationDB(db_path=os.path.join(tmpdir, "ver.db"))
        svc = ReconciliationService()
        mock_extraction = DeliveryNoteExtraction(
            vendor_name="Al-Jazeera",
            document_number="DN-VER-01",
            currency="QAR",
            items=[
                ExtractedLineItem(
                    row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                    ordered_qty=20, document_received_qty=20,
                    unit_price=42.50, visual_confidence=0.96,
                ),
            ],
        )

        with patch("api.services.reconciliation_service.db", temp_db), patch.object(
            svc, "_extract_delivery_note", new=AsyncMock(return_value=(mock_extraction, TokenUsage()))
        ), patch.object(
            svc, "_retrieve_policy_context", new=AsyncMock(return_value=("", []))
        ):
            res = asyncio.run(
                svc.reconcile(image_base64="ZmFrZQ==", mime_type="image/jpeg", require_voice=True)
            )
            assert res.status == "awaiting_evidence"
            assert res.version == 1

            # Update with valid expected_version=1 -> bumps to version 2
            new_ver = temp_db.save_reconciliation(res, expected_version=1)
            assert new_ver == 2

            # Stale expected_version=1 must raise SESSION_CONFLICT
            with pytest.raises(ValueError, match="SESSION_CONFLICT"):
                temp_db.save_reconciliation(res, expected_version=1)


def test_duplicate_evidence_idempotency_and_concurrent_serialization():
    import asyncio
    from api.services.reconciliation_service import ReconciliationService

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_db = ReconciliationDB(db_path=os.path.join(tmpdir, "idem.db"))
        svc = ReconciliationService()
        mock_extraction = DeliveryNoteExtraction(
            vendor_name="Al-Jazeera",
            document_number="DN-IDEM-01",
            currency="QAR",
            items=[
                ExtractedLineItem(
                    row_id=1, sku="SKU-PVC-110", description="UPVC Pipe",
                    ordered_qty=20, document_received_qty=20,
                    unit_price=42.50, visual_confidence=0.96,
                ),
            ],
        )

        link_calls = {"count": 0}

        async def slow_link(extraction, transcript, follow_up, policy):
            link_calls["count"] += 1
            await asyncio.sleep(0.05)
            return CrossModalPlan(approve_unmentioned_rows=True, mutations=[]), TokenUsage()

        with patch("api.services.reconciliation_service.db", temp_db), patch.object(
            svc, "_extract_delivery_note", new=AsyncMock(return_value=(mock_extraction, TokenUsage()))
        ), patch.object(
            svc, "_retrieve_policy_context", new=AsyncMock(return_value=("", []))
        ), patch.object(
            svc, "_link_and_disambiguate", new=slow_link
        ):
            initial = asyncio.run(svc.reconcile(image_base64="ZmFrZQ==", mime_type="image/jpeg"))

            # 1. Duplicate submission with same Idempotency-Key skips linking on 2nd call
            r1 = asyncio.run(
                svc.add_evidence(initial.session_id, follow_up_text="Note A", idempotency_key="key-1")
            )
            calls_after_first = link_calls["count"]
            r2 = asyncio.run(
                svc.add_evidence(initial.session_id, follow_up_text="Note A", idempotency_key="key-1")
            )
            assert link_calls["count"] == calls_after_first
            assert r2.version == r1.version == 2

            # 2. Two concurrent distinct updates serialize via per-session lock (no lost update!)
            async def run_concurrent():
                return await asyncio.gather(
                    svc.add_evidence(initial.session_id, follow_up_text="Note B"),
                    svc.add_evidence(initial.session_id, follow_up_text="Note C"),
                )

            asyncio.run(run_concurrent())
            final = temp_db.get_reconciliation(initial.session_id)
            assert final is not None
            assert final.version == 4
            assert "Note B" in (final.follow_up_text or "")
            assert "Note C" in (final.follow_up_text or "")


def test_retry_budget_caps_retries():
    import asyncio
    import httpx
    import pytest
    from openai import APIConnectionError
    from api.services.reconciliation_service import _call_with_retry

    budget = {"used": 2, "max": 3}  # Only 1 retry left in shared budget
    attempts = {"count": 0}

    async def always_fail():
        attempts["count"] += 1
        raise APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))

    with pytest.raises(APIConnectionError):
        asyncio.run(_call_with_retry(always_fail, max_retries=5, base_delay=0.01, retry_budget=budget))

    assert attempts["count"] == 2  # 1 initial + 1 retry before budget hit 3/3
    assert budget["used"] == 3


def test_hmac_signed_audit_chain_rejects_forged_rehash():
    import hashlib
    from api.core.config import settings

    prev_secret = settings.AUDIT_SIGNING_SECRET
    settings.AUDIT_SIGNING_SECRET = "super-secret-hmac-key"
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            test_db = ReconciliationDB(db_path=os.path.join(tmpdir, "hmac.db"))
            result = ReconciliationResult(
                session_id="REC-HMAC01",
                vendor_name="Al-Jazeera",
                document_number="DN-500",
                currency="QAR",
                rows=[
                    ReconciledRow(
                        row_id=1, sku="SKU-CP-22", description="Copper Pipe",
                        ordered_qty=50, document_received_qty=50, received_qty=50,
                        accepted_qty=50, invoice_unit_price=138.0, reconciled_unit_price=138.0,
                        line_total=6900.0, status="auto_approved",
                    )
                ],
                auto_approved_count=1,
                flagged_count=0,
                status="completed",
                stage_latencies_ms={"total_ms": 1000.0},
            )
            test_db.save_reconciliation(result)
            test_db.approve_and_commit("REC-HMAC01", "Tariq", [])
            assert test_db.verify_audit_chain("REC-HMAC01") is True

            # Attacker modifies actor AND recomputes a plain SHA-256 hash without knowing the HMAC secret
            logs = test_db.get_audit_logs("REC-HMAC01")
            entry = logs[0]
            forged_payload = f"{entry['prev_hash']}|{entry['session_id']}|{entry['row_id']}|Mallory|{entry['action']}|{entry['old_value']}|{entry['new_value']}|{entry['timestamp']}"
            forged_hash = hashlib.sha256(forged_payload.encode("utf-8")).hexdigest()
            with test_db._connect() as conn:
                conn.execute(
                    "UPDATE audit_logs SET actor = 'Mallory', entry_hash = ? WHERE id = ?",
                    (forged_hash, entry["id"]),
                )
            assert test_db.verify_audit_chain("REC-HMAC01") is False
    finally:
        settings.AUDIT_SIGNING_SECRET = prev_secret


def test_async_reconcile_job_returns_202_and_completes():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")
    from api.main import app

    client = TestClient(app)
    mock_result = ReconciliationResult(
        session_id="REC-ASYNC01",
        vendor_name="Al-Jazeera",
        document_number="DN-600",
        currency="QAR",
        rows=[
            ReconciledRow(
                row_id=1, description="UPVC Pipe", ordered_qty=20,
                document_received_qty=20, received_qty=20, accepted_qty=20,
                invoice_unit_price=42.5, reconciled_unit_price=42.5,
                line_total=850.0, status="auto_approved",
            )
        ],
        auto_approved_count=1,
        flagged_count=0,
        status="completed",
        stage_latencies_ms={"total_ms": 900.0},
    )

    with patch(
        "api.services.reconciliation_service.reconciliation_service.reconcile",
        new=AsyncMock(return_value=mock_result),
    ):
        resp = client.post(
            "/api/reconcile/async",
            files={"image": ("dn.jpg", b"fake-image-bytes", "image/jpeg")},
            data={"follow_up_text": "approve all"},
        )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    poll = client.get(f"/api/jobs/{job_id}")
    assert poll.status_code == 200
    assert poll.json()["status"] == "completed"
    assert poll.json()["session_id"] == "REC-ASYNC01"
