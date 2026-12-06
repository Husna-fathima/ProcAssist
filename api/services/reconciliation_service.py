import asyncio
import hashlib
import io
import json
import logging
import os
import re
import time
import uuid
from typing import Dict, List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

TRANSIENT_OPENAI_ERRORS = (
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)


MAX_TOTAL_RETRIES_PER_REQUEST = 3


async def _call_with_retry(
    coro_factory,
    *,
    max_retries: int = 2,
    base_delay: float = 0.4,
    retry_budget: Optional[Dict[str, int]] = None,
):
    """Execute an async OpenAI call with bounded exponential-backoff retries and optional shared request budget."""
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except TRANSIENT_OPENAI_ERRORS as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            if retry_budget is not None:
                if retry_budget.get("used", 0) >= retry_budget.get("max", MAX_TOTAL_RETRIES_PER_REQUEST):
                    raise
                retry_budget["used"] = retry_budget.get("used", 0) + 1
            delay = base_delay * (2 ** attempt)
            logger.warning(
                json.dumps({
                    "event": "openai_transient_retry",
                    "attempt": attempt + 1,
                    "delay_s": delay,
                    "error": type(exc).__name__,
                })
            )
            await asyncio.sleep(delay)
    raise last_exc

from api.core.config import settings
from api.models.reconciliation import (
    CrossModalPlan,
    DeliveryNoteExtraction,
    ReconciledRow,
    ReconciliationResult,
    TokenUsage,
    VoiceMutation,
)
from api.services.db import PALLET_DAMAGE_DEDUCTION_QAR, db
from api.services.voice_service import voice_service

logger = logging.getLogger("omniassist.reconcile")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

PROMPT_VERSION = "v1.2-crossmodal-no-guess"

# Approximate GPT-4o pricing (USD per 1M tokens) for telemetry estimation
GPT4O_INPUT_COST_PER_1M = 2.50
GPT4O_OUTPUT_COST_PER_1M = 10.00

VISUAL_CONFIDENCE_THRESHOLD = 0.85
ACOUSTIC_CONFIDENCE_THRESHOLD = 0.68
PRICE_VARIANCE_TOLERANCE = 0.02
SHORTAGE_TOLERANCE_PCT = 0.0  # Exact match required; any shortage flags for review


def parse_policy_prices(policy_docs_text: str) -> Dict[str, float]:
    """
    Extract SKU -> latest revised unit price (QAR) from retrieved supplier price memos.
    Requires pipe-separated rows with a valid SKU-XXX code and numeric price columns,
    ignoring dates, memo IDs, or non-price text.
    """
    prices: Dict[str, float] = {}
    price_cell_re = re.compile(r"^[\d,]+\.\d{2}(?:\s*\(.*\))?$")
    for line in policy_docs_text.splitlines():
        if "|" not in line or "SKU-" not in line:
            continue
        cells = [c.strip() for c in line.split("|") if c.strip()]
        if len(cells) < 3:
            continue
        sku_match = re.match(r"^(SKU-[A-Z0-9-]+)$", cells[0])
        if not sku_match:
            continue
        sku = sku_match.group(1)
        # Prefer the rightmost cell that strictly matches a decimal price (e.g., 138.00)
        for candidate in reversed(cells[2:]):
            if price_cell_re.match(candidate):
                num_match = re.match(r"([\d,]+\.\d{2})", candidate)
                if num_match:
                    prices[sku] = float(num_match.group(1).replace(",", ""))
                    break
    return prices


def parse_pallet_deduction_qar(policy_docs_text: str) -> Optional[float]:
    """
    Extract contractual damaged pallet deduction (QAR) from retrieved policy text.
    Returns None if no explicit policy rate is found (never silently falls back).
    """
    m = re.search(r"([\d,]+\.?\d*)\s*QAR\s*per\s*damaged\s*pallet", policy_docs_text, re.IGNORECASE)
    if m:
        return float(m.group(1).replace(",", ""))
    return None


def load_structured_price_records() -> Dict[str, float]:
    """
    Load deterministic SKU -> unit price records from local supplier price files
    so exact pricing does not depend solely on FAISS top-k retrieval.
    """
    merged: Dict[str, float] = {}
    for fname in ("supplier_prices.txt", "supplier_price_memo.txt"):
        path = os.path.join(settings.DATA_DIR, fname)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                merged.update(parse_policy_prices(f.read()))
    return merged


UNCERTAINTY_CUES = (" or ", "hard to hear", "unclear", "maybe", "not sure", "either ")


def apply_reconciliation_rules(
    extraction: DeliveryNoteExtraction,
    plan: CrossModalPlan,
    policy_prices: Dict[str, float],
    global_acoustic_confidence: Optional[float] = None,
    transcript: str = "",
    pallet_deduction_qar: Optional[float] = PALLET_DAMAGE_DEDUCTION_QAR,
) -> List[ReconciledRow]:
    """
    Deterministic rules & confidence router.
    - Never auto-approves when document_received_qty is missing and no voice update exists.
    - Preserves unresolved acoustic ambiguity (received_qty=None).
    - Separates damaged_units (unit price) from damaged_pallets (contractual pallet fee).
    - Keeps acoustic_confidence=None when no audio was provided.
    - Detects duplicate mutations, unknown row references, SKU mismatches, and missing policy rates.
    """
    mutation_map: Dict[int, VoiceMutation] = {}
    duplicate_row_ids = set()
    for m in plan.mutations:
        if m.row_id in mutation_map:
            duplicate_row_ids.add(m.row_id)
        mutation_map[m.row_id] = m

    extracted_row_ids = {item.row_id for item in extraction.items}
    reconciled: List[ReconciledRow] = []
    transcript_lower = (transcript or "").lower()
    transcript_has_uncertainty = any(cue in transcript_lower for cue in UNCERTAINTY_CUES)

    for item in extraction.items:
        mut = mutation_map.get(item.row_id)
        flag_reasons: List[str] = []

        if item.row_id in duplicate_row_ids:
            flag_reasons.append(f"Duplicate voice/text mutations detected for row {item.row_id}")

        doc_qty = item.document_received_qty
        received_qty: Optional[float] = doc_qty
        damaged_units = 0.0
        damaged_pallets = 0.0
        candidate_numbers: List[float] = []
        acoustic_conf: Optional[float] = global_acoustic_confidence
        apply_revised = plan.global_apply_revised_price
        notes_parts: List[str] = []

        if mut:
            if mut.reference_ambiguous:
                flag_reasons.append(
                    "Ambiguous item reference in voice/text; could match multiple rows"
                )
            if (
                mut.sku
                and item.sku
                and mut.sku.strip().upper() != item.sku.strip().upper()
            ):
                flag_reasons.append(
                    f"SKU mismatch: document '{item.sku}' vs voice/text '{mut.sku}'"
                )

            damaged_units = mut.damaged_units
            damaged_pallets = mut.damaged_pallets
            apply_revised = apply_revised or mut.apply_revised_price
            candidate_numbers = list(mut.candidate_numbers)
            acoustic_conf = (
                min(mut.acoustic_confidence, global_acoustic_confidence)
                if global_acoustic_confidence is not None
                else mut.acoustic_confidence
            )
            notes_parts.append(mut.reasoning)

            has_ambiguity = (
                len(candidate_numbers) > 1
                or (mut.quantity_mentioned and mut.received_qty is None)
                or (mut.received_qty is None and acoustic_conf < ACOUSTIC_CONFIDENCE_THRESHOLD)
                or (transcript_has_uncertainty and mut.received_qty is not None and len(candidate_numbers) > 0)
            )
            if mut.quantity_mentioned:
                if mut.received_qty is None or has_ambiguity:
                    received_qty = None
                    flag_reasons.append(
                        f"Unresolved site-reported quantity (candidates {candidate_numbers}, conf {acoustic_conf:.2f}); supervisor confirmation required"
                    )
                else:
                    received_qty = mut.received_qty
                    if doc_qty is not None and mut.received_qty != doc_qty:
                        flag_reasons.append(
                            f"Voice qty ({mut.received_qty}) differs from document delivered qty ({doc_qty})"
                        )
            elif has_ambiguity:
                received_qty = None
                flag_reasons.append(
                    f"Unresolved acoustic quantity ambiguity {candidate_numbers} (conf {acoustic_conf:.2f})"
                )
            elif mut.received_qty is not None:
                received_qty = mut.received_qty
                if doc_qty is not None and mut.received_qty != doc_qty:
                    flag_reasons.append(
                        f"Voice qty ({mut.received_qty}) differs from document delivered qty ({doc_qty})"
                    )
        else:
            if doc_qty is None:
                flag_reasons.append("Missing delivered quantity on document and no voice confirmation")

        if item.visual_confidence < VISUAL_CONFIDENCE_THRESHOLD:
            flag_reasons.append(
                f"Low visual OCR confidence ({item.visual_confidence:.2f} < {VISUAL_CONFIDENCE_THRESHOLD})"
            )

        has_numeric_mutation = bool(
            mut
            and (
                (mut.received_qty is not None and mut.received_qty != item.ordered_qty)
                or mut.damaged_units > 0
                or mut.damaged_pallets > 0
                or len(candidate_numbers) > 1
            )
        )
        if (
            mut
            and has_numeric_mutation
            and acoustic_conf is not None
            and acoustic_conf < ACOUSTIC_CONFIDENCE_THRESHOLD
            and not any("acoustic" in r.lower() for r in flag_reasons)
        ):
            flag_reasons.append(
                f"Low acoustic confidence ({acoustic_conf:.2f} < {ACOUSTIC_CONFIDENCE_THRESHOLD})"
            )

        if received_qty is not None:
            if received_qty > item.ordered_qty:
                flag_reasons.append(
                    f"Over-delivery: received {received_qty} > ordered {item.ordered_qty}"
                )
            elif received_qty < item.ordered_qty:
                shortage_pct = (
                    (item.ordered_qty - received_qty) / item.ordered_qty
                    if item.ordered_qty > 0
                    else 1.0
                )
                if shortage_pct > SHORTAGE_TOLERANCE_PCT:
                    flag_reasons.append(
                        f"Shortage ({shortage_pct * 100:.1f}%): received {received_qty} of {item.ordered_qty}"
                    )
            if damaged_units > received_qty:
                flag_reasons.append(
                    f"Invalid damage: damaged units ({damaged_units}) exceed received quantity ({received_qty})"
                )

        if damaged_units > 0:
            flag_reasons.append(f"Damaged units reported: {damaged_units} unit(s)")

        pallet_policy_missing = False
        if damaged_pallets > 0:
            if extraction.currency.upper() != "QAR":
                pallet_policy_missing = True
                flag_reasons.append(
                    f"Damaged pallets ({damaged_pallets}) require manual currency conversion ({extraction.currency})"
                )
            elif pallet_deduction_qar is None:
                pallet_policy_missing = True
                flag_reasons.append(
                    f"Damaged pallets ({damaged_pallets}) reported, but contractual pallet deduction policy is unavailable"
                )
            else:
                flag_reasons.append(
                    f"Damaged pallets reported: {damaged_pallets} pallet(s) (-{damaged_pallets * pallet_deduction_qar:.2f} {extraction.currency})"
                )

        invoice_price = item.unit_price
        policy_price = policy_prices.get(item.sku or "")
        reconciled_price = invoice_price

        if invoice_price is None:
            flag_reasons.append("Missing unit price on document")
        elif apply_revised and (policy_price is None or policy_price <= 0):
            flag_reasons.append(
                f"Revised price requested, but no valid policy/memo price found for SKU '{item.sku}'"
            )
        elif policy_price is not None and policy_price > 0:
            variance = abs(invoice_price - policy_price) / policy_price
            if apply_revised:
                reconciled_price = policy_price
                if variance > PRICE_VARIANCE_TOLERANCE:
                    flag_reasons.append(
                        f"Revised price applied: {invoice_price:.2f} -> {policy_price:.2f} {extraction.currency}"
                    )
            elif variance > PRICE_VARIANCE_TOLERANCE:
                flag_reasons.append(
                    f"Price variance ({variance * 100:.1f}%): invoice {invoice_price:.2f} vs policy {policy_price:.2f}"
                )

        if not mut and not plan.approve_unmentioned_rows:
            flag_reasons.append("Unconfirmed row (auto-approval not authorized by speaker)")

        accepted_qty: Optional[float] = None
        line_total: Optional[float] = None
        if received_qty is not None:
            accepted_qty = round(max(0.0, received_qty - damaged_units), 2)
            if not pallet_policy_missing:
                pallet_ded = (damaged_pallets * (pallet_deduction_qar or 0.0)) if damaged_pallets > 0 else 0.0
                line_total = round(
                    max(0.0, (accepted_qty * (reconciled_price or 0.0)) - pallet_ded),
                    2,
                )

        overall_conf = (
            round(min(item.visual_confidence, acoustic_conf), 3)
            if acoustic_conf is not None
            else round(item.visual_confidence, 3)
        )
        status = "flagged_for_review" if flag_reasons else "auto_approved"
        if status == "auto_approved":
            priority = "LOW"
        elif any(
            kw in r.lower()
            for r in flag_reasons
            for kw in ("unresolved", "ambigu", "over-delivery", "sku mismatch", "duplicate", "nonexistent")
        ):
            priority = "HIGH"
        else:
            priority = "MEDIUM"

        reconciled.append(
            ReconciledRow(
                row_id=item.row_id,
                sku=item.sku,
                description=item.description,
                ordered_qty=item.ordered_qty,
                document_received_qty=doc_qty,
                received_qty=received_qty,
                damaged_units=damaged_units,
                damaged_pallets=damaged_pallets,
                accepted_qty=accepted_qty,
                candidate_numbers=candidate_numbers,
                invoice_unit_price=invoice_price,
                policy_unit_price=policy_price,
                reconciled_unit_price=reconciled_price,
                line_total=line_total,
                visual_confidence=item.visual_confidence,
                acoustic_confidence=acoustic_conf,
                overall_confidence=overall_conf,
                status=status,
                priority=priority,
                flag_reasons=flag_reasons,
                notes="; ".join(notes_parts) if notes_parts else None,
            )
        )

    # Surface mutations referencing nonexistent rows instead of silently ignoring them
    for m in plan.mutations:
        if m.row_id not in extracted_row_ids:
            reconciled.append(
                ReconciledRow(
                    row_id=m.row_id,
                    sku=m.sku,
                    description="[UNMATCHED VOICE/TEXT REFERENCE]",
                    ordered_qty=0.0,
                    document_received_qty=None,
                    received_qty=None,
                    status="flagged_for_review",
                    flag_reasons=[f"Voice/text mutation referenced nonexistent row_id {m.row_id}"],
                    notes=m.reasoning,
                )
            )

    return reconciled


class ReconciliationService:
    """Async Cross-Modal State Reconciliation Engine."""

    def __init__(self):
        self._client: Optional[AsyncOpenAI] = None
        self._vectorstore: Optional[FAISS] = None
        self._session_locks: Dict[str, asyncio.Lock] = {}

    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        if session_id not in self._session_locks:
            self._session_locks[session_id] = asyncio.Lock()
        return self._session_locks[session_id]

    @property
    def client(self) -> AsyncOpenAI:
        if self._client is None:
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not set.")
            self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        return self._client

    def preload_vectorstore(self) -> FAISS:
        """Load FAISS index once at startup; fail explicitly if missing or invalid."""
        if self._vectorstore is not None:
            return self._vectorstore
        faiss_index = os.path.join(settings.CHROMA_DB_DIR, "index.faiss")
        if not os.path.exists(faiss_index):
            raise RuntimeError(f"FAISS index not found at {faiss_index}. Run 'python -m api.services.ingest' first.")
        if not settings.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is required to initialize FAISS embeddings.")
        try:
            embeddings = OpenAIEmbeddings(openai_api_key=settings.OPENAI_API_KEY)
            self._vectorstore = FAISS.load_local(
                settings.CHROMA_DB_DIR, embeddings, allow_dangerous_deserialization=True
            )
            logger.info(json.dumps({"event": "faiss_preloaded", "index_path": faiss_index}))
            return self._vectorstore
        except Exception as exc:
            raise RuntimeError(f"Failed to load FAISS index from {settings.CHROMA_DB_DIR}: {exc}") from exc

    def refresh_vectorstore(self) -> FAISS:
        """Force-reload FAISS index from disk so updated policy/price memos take effect without restart."""
        self._vectorstore = None
        return self.preload_vectorstore()

    def _get_vectorstore(self) -> FAISS:
        return self.preload_vectorstore()

    async def _extract_delivery_note(
        self, image_base64: str, mime_type: str
    ) -> Tuple[DeliveryNoteExtraction, TokenUsage]:
        resp = await self.client.beta.chat.completions.parse(
            model="gpt-4o",
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precision procurement document parser. Extract every line item "
                        "from the Delivery Note / Commercial Invoice image into a 1-based row_id table. "
                        "Distinguish ordered_qty from document_received_qty (the delivered quantity physically "
                        "printed or handwritten on the document, if present; otherwise null). "
                        "Score visual_confidence conservatively (below 0.85 if blurry, crooked, or partially obscured)."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract all line items, vendor, and document number."},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                        },
                    ],
                },
            ],
            response_format=DeliveryNoteExtraction,
        )
        parsed = resp.choices[0].message.parsed or DeliveryNoteExtraction()
        usage = resp.usage
        tokens = TokenUsage(
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )
        return parsed, tokens

    async def _retrieve_policy_context(self, query: str) -> Tuple[str, List[str]]:
        def _search() -> Tuple[str, List[str]]:
            vs = self._get_vectorstore()
            if not vs:
                return "", []
            docs = vs.similarity_search(query, k=8)
            text = "\n\n".join(d.page_content for d in docs)
            citations = sorted({os.path.basename(d.metadata.get("source", "knowledge_base")) for d in docs})
            return text, citations

        return await asyncio.to_thread(_search)

    async def _link_and_disambiguate(
        self,
        extraction: DeliveryNoteExtraction,
        transcript: str,
        follow_up_text: str,
        policy_context: str,
    ) -> Tuple[CrossModalPlan, TokenUsage]:
        if not transcript.strip() and not follow_up_text.strip():
            # Fail-safe: without site audio or text confirmation, do not auto-approve rows
            return CrossModalPlan(approve_unmentioned_rows=False, mutations=[]), TokenUsage()

        rows_json = json.dumps([item.model_dump() for item in extraction.items], indent=2)
        prompt = (
            f"Extracted Delivery Note Rows:\n{rows_json}\n\n"
            f"Site Engineer Voice Transcript:\n{transcript or '(none)'}\n\n"
            f"Follow-up Text:\n{follow_up_text or '(none)'}\n\n"
            f"Procurement Policy & Price Memos:\n{policy_context or '(none)'}\n\n"
            "Map every voice/text instruction to exact row_id(s). "
            "Set approve_unmentioned_rows=true ONLY if the speaker or follow-up text explicitly authorizes "
            "approving all or remaining unmentioned rows (e.g., 'approve all', 'approve all except...'). "
            "Otherwise set approve_unmentioned_rows=false. "
            "Set quantity_mentioned=true whenever the speaker attempts to report or change a row's quantity "
            "(and false for damage-only or price-only instructions). "
            "Distinguish damaged_units (product boxes/units) from damaged_pallets (shipping pallets).\n"
            "CRITICAL AMBIGUITY RULE:\n"
            "If a spoken quantity is acoustically ambiguous, do not select a candidate based on "
            "whether it matches the delivery note. Preserve all plausible candidate numbers. "
            "Set received_qty to null if the quantity cannot be resolved. "
            "Lower acoustic_confidence (<0.80) and flag the row for human review."
        )

        resp = await self.client.beta.chat.completions.parse(
            model="gpt-4o",
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a cross-modal procurement reconciliation engine. "
                        "Link Arabic/English code-switched speech and text updates to exact row_ids "
                        "without guessing ambiguous spoken numbers."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            response_format=CrossModalPlan,
        )
        parsed = resp.choices[0].message.parsed or CrossModalPlan()
        usage = resp.usage
        tokens = TokenUsage(
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
        )
        return parsed, tokens

    async def reconcile(
        self,
        image_base64: str,
        mime_type: str = "image/jpeg",
        audio_bytes: Optional[bytes] = None,
        audio_filename: str = "voice.wav",
        follow_up_text: str = "",
        require_voice: bool = False,
    ) -> ReconciliationResult:
        t_start = time.perf_counter()
        session_id = f"REC-{uuid.uuid4().hex[:10].upper()}"
        latencies: Dict[str, float] = {}
        asr_timeout_reason: Optional[str] = None
        retry_budget = {"used": 0, "max": MAX_TOTAL_RETRIES_PER_REQUEST}

        async def _timed_vision():
            t0 = time.perf_counter()
            try:
                res = await asyncio.wait_for(
                    _call_with_retry(
                        lambda: self._extract_delivery_note(image_base64, mime_type),
                        retry_budget=retry_budget,
                    ),
                    timeout=settings.VISION_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"Vision extraction timed out after {settings.VISION_TIMEOUT_SECONDS}s"
                ) from exc
            latencies["vision_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return res

        async def _timed_asr() -> Tuple[str, Optional[float]]:
            nonlocal asr_timeout_reason
            if not audio_bytes:
                latencies["asr_ms"] = 0.0
                return "", None
            t0 = time.perf_counter()

            def _make_asr_coro():
                buf = io.BytesIO(audio_bytes)
                buf.name = audio_filename
                return voice_service.atranscribe_audio(buf)

            try:
                res = await asyncio.wait_for(
                    _call_with_retry(_make_asr_coro, retry_budget=retry_budget),
                    timeout=settings.ASR_TIMEOUT_SECONDS,
                )
            except (asyncio.TimeoutError, *TRANSIENT_OPENAI_ERRORS) as exc:
                latencies["asr_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                if isinstance(exc, asyncio.TimeoutError):
                    asr_timeout_reason = (
                        f"Voice transcription timed out after {settings.ASR_TIMEOUT_SECONDS}s; "
                        "supervisor review required"
                    )
                else:
                    asr_timeout_reason = (
                        f"Voice transcription unavailable ({type(exc).__name__}); "
                        "supervisor review required"
                    )
                logger.warning(
                    json.dumps({
                        "session_id": session_id,
                        "event": "asr_degraded",
                        "error": type(exc).__name__,
                        "timeout_s": settings.ASR_TIMEOUT_SECONDS,
                    })
                )
                return "", None
            latencies["asr_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return res

        async def _timed_rag():
            t0 = time.perf_counter()
            query = f"supplier revised unit price memo tolerance damaged pallet {follow_up_text}"
            res = await self._retrieve_policy_context(query)
            latencies["rag_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            return res

        # Stage 1: Parallel Vision + ASR + RAG
        (extraction, vision_tokens), (transcript, global_acoustic_conf), (policy_text, citations) = (
            await asyncio.gather(_timed_vision(), _timed_asr(), _timed_rag())
        )
        if not extraction.items:
            raise ValueError("Empty delivery note extraction: no line items detected.")

        # Stage 2: Cross-Modal Entity Linking & Disambiguation
        t_link = time.perf_counter()
        try:
            plan, link_tokens = await asyncio.wait_for(
                _call_with_retry(
                    lambda: self._link_and_disambiguate(extraction, transcript, follow_up_text, policy_text)
                ),
                timeout=settings.RECONCILIATION_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Cross-modal linking timed out after {settings.RECONCILIATION_TIMEOUT_SECONDS}s"
            ) from exc
        latencies["reconciliation_ms"] = round((time.perf_counter() - t_link) * 1000, 1)

        if asr_timeout_reason:
            # Fail-safe: never auto-approve rows when voice note timed out
            plan.approve_unmentioned_rows = False

        # Stage 3: Deterministic Rules & Confidence Routing
        # Merge deterministic local price records with any RAG-retrieved memo prices
        policy_prices = load_structured_price_records()
        policy_prices.update(parse_policy_prices(policy_text))
        pallet_fee = parse_pallet_deduction_qar(policy_text)
        rows = apply_reconciliation_rules(
            extraction=extraction,
            plan=plan,
            policy_prices=policy_prices,
            global_acoustic_confidence=global_acoustic_conf,
            transcript=transcript,
            pallet_deduction_qar=pallet_fee,
        )
        if asr_timeout_reason:
            for row in rows:
                row.status = "flagged_for_review"
                if asr_timeout_reason not in row.flag_reasons:
                    row.flag_reasons.append(asr_timeout_reason)

        latencies["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)

        total_tokens = TokenUsage(
            prompt_tokens=vision_tokens.prompt_tokens + link_tokens.prompt_tokens,
            completion_tokens=vision_tokens.completion_tokens + link_tokens.completion_tokens,
            total_tokens=vision_tokens.total_tokens + link_tokens.total_tokens,
        )
        est_cost = round(
            (total_tokens.prompt_tokens / 1_000_000) * GPT4O_INPUT_COST_PER_1M
            + (total_tokens.completion_tokens / 1_000_000) * GPT4O_OUTPUT_COST_PER_1M,
            5,
        )

        auto_count = sum(1 for r in rows if r.status == "auto_approved")
        flagged_count = sum(1 for r in rows if r.status == "flagged_for_review")
        session_status = (
            "awaiting_evidence"
            if (require_voice and not audio_bytes)
            else ("needs_review" if flagged_count > 0 else "completed")
        )

        result = ReconciliationResult(
            session_id=session_id,
            vendor_name=extraction.vendor_name,
            document_number=extraction.document_number,
            currency=extraction.currency,
            transcript=transcript or (f"[ASR TIMEOUT] {asr_timeout_reason}" if asr_timeout_reason else None),
            follow_up_text=follow_up_text or None,
            policy_citations=citations,
            rows=rows,
            auto_approved_count=auto_count,
            flagged_count=flagged_count,
            status=session_status,
            stage_latencies_ms=latencies,
            token_usage=total_tokens,
            estimated_cost_usd=est_cost,
        )
        t_db = time.perf_counter()
        db.save_reconciliation(result, extraction=extraction)
        latencies["db_ms"] = round((time.perf_counter() - t_db) * 1000, 1)

        logger.info(
            json.dumps({
                "session_id": session_id,
                "model": "gpt-4o+whisper-1",
                "prompt_version": PROMPT_VERSION,
                "latencies_ms": latencies,
                "tokens": total_tokens.total_tokens,
                "cost_usd": est_cost,
                "auto_approved": auto_count,
                "flagged": flagged_count,
                "status": result.status,
            })
        )
        return result

    async def add_evidence(
        self,
        session_id: str,
        audio_bytes: Optional[bytes] = None,
        audio_filename: str = "voice.wav",
        follow_up_text: str = "",
        idempotency_key: Optional[str] = None,
    ) -> ReconciliationResult:
        """
        Attach late-arriving voice note and/or follow-up text to an existing session
        and re-run cross-modal linking + deterministic rules without re-running Vision.
        Protected by per-session asyncio.Lock, SHA-256/Idempotency-Key deduplication,
        and optimistic version locking in SQLite.
        """
        async with self._get_session_lock(session_id):
            existing = db.get_reconciliation(session_id)
            if not existing:
                raise KeyError(f"Reconciliation session '{session_id}' not found.")
            if existing.status == "committed":
                raise ValueError("ALREADY_COMMITTED: Cannot add evidence to a committed GRN session.")

            content_hash = hashlib.sha256(
                (audio_bytes or b"") + b"|" + follow_up_text.strip().encode("utf-8")
            ).hexdigest()
            idem_key = (idempotency_key or "").strip() or content_hash

            if db.has_evidence_submission(session_id, idem_key):
                logger.info(
                    json.dumps({
                        "session_id": session_id,
                        "event": "evidence_duplicate_skipped",
                        "idempotency_key": idem_key,
                    })
                )
                return existing

            extraction = db.get_extraction(session_id)
            if not extraction or not extraction.items:
                raise ValueError("NO_EXTRACTION: Session has no saved delivery-note extraction.")

            expected_version = existing.version
            t_start = time.perf_counter()
            latencies: Dict[str, float] = {"vision_ms": 0.0}
            asr_timeout_reason: Optional[str] = None
            retry_budget = {"used": 0, "max": MAX_TOTAL_RETRIES_PER_REQUEST}

            async def _timed_asr() -> Tuple[str, Optional[float]]:
                nonlocal asr_timeout_reason
                if not audio_bytes:
                    latencies["asr_ms"] = 0.0
                    return "", None
                t0 = time.perf_counter()

                def _make_asr_coro():
                    buf = io.BytesIO(audio_bytes)
                    buf.name = audio_filename
                    return voice_service.atranscribe_audio(buf)

                try:
                    res = await asyncio.wait_for(
                        _call_with_retry(_make_asr_coro, retry_budget=retry_budget),
                        timeout=settings.ASR_TIMEOUT_SECONDS,
                    )
                except (asyncio.TimeoutError, *TRANSIENT_OPENAI_ERRORS) as exc:
                    latencies["asr_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    asr_timeout_reason = (
                        f"Voice transcription failed ({type(exc).__name__}); supervisor review required"
                    )
                    return "", None
                latencies["asr_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                return res

            combined_followup = "\n".join(
                p for p in [existing.follow_up_text or "", follow_up_text.strip()] if p
            ).strip()

            async def _timed_rag():
                t0 = time.perf_counter()
                query = f"supplier revised unit price memo tolerance damaged pallet {combined_followup}"
                res = await self._retrieve_policy_context(query)
                latencies["rag_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                return res

            (new_transcript, global_acoustic_conf), (policy_text, citations) = await asyncio.gather(
                _timed_asr(), _timed_rag()
            )

            prev_transcript = existing.transcript or ""
            if prev_transcript.startswith("[ASR TIMEOUT]"):
                prev_transcript = ""
            combined_transcript = "\n".join(
                p for p in [prev_transcript, new_transcript.strip()] if p
            ).strip()

            t_link = time.perf_counter()
            try:
                plan, link_tokens = await asyncio.wait_for(
                    _call_with_retry(
                        lambda: self._link_and_disambiguate(
                            extraction, combined_transcript, combined_followup, policy_text
                        ),
                        retry_budget=retry_budget,
                    ),
                    timeout=settings.RECONCILIATION_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"Cross-modal linking timed out after {settings.RECONCILIATION_TIMEOUT_SECONDS}s"
                ) from exc
            latencies["reconciliation_ms"] = round((time.perf_counter() - t_link) * 1000, 1)

            if asr_timeout_reason:
                plan.approve_unmentioned_rows = False

            policy_prices = load_structured_price_records()
            policy_prices.update(parse_policy_prices(policy_text))
            pallet_fee = parse_pallet_deduction_qar(policy_text)
            rows = apply_reconciliation_rules(
                extraction=extraction,
                plan=plan,
                policy_prices=policy_prices,
                global_acoustic_confidence=global_acoustic_conf,
                transcript=combined_transcript,
                pallet_deduction_qar=pallet_fee,
            )
            if asr_timeout_reason:
                for row in rows:
                    row.status = "flagged_for_review"
                    if asr_timeout_reason not in row.flag_reasons:
                        row.flag_reasons.append(asr_timeout_reason)

            latencies["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
            est_cost = round(
                (link_tokens.prompt_tokens / 1_000_000) * GPT4O_INPUT_COST_PER_1M
                + (link_tokens.completion_tokens / 1_000_000) * GPT4O_OUTPUT_COST_PER_1M,
                5,
            )
            auto_count = sum(1 for r in rows if r.status == "auto_approved")
            flagged_count = sum(1 for r in rows if r.status == "flagged_for_review")

            result = ReconciliationResult(
                session_id=session_id,
                version=expected_version,
                vendor_name=extraction.vendor_name,
                document_number=extraction.document_number,
                currency=extraction.currency,
                transcript=combined_transcript or (f"[ASR TIMEOUT] {asr_timeout_reason}" if asr_timeout_reason else None),
                follow_up_text=combined_followup or None,
                policy_citations=citations,
                rows=rows,
                auto_approved_count=auto_count,
                flagged_count=flagged_count,
                status="needs_review" if flagged_count > 0 else "completed",
                stage_latencies_ms=latencies,
                token_usage=link_tokens,
                estimated_cost_usd=est_cost,
            )
            db.save_reconciliation(result, extraction=extraction, expected_version=expected_version)
            db.record_evidence_submission(session_id, idem_key, content_hash)
            logger.info(
                json.dumps({
                    "session_id": session_id,
                    "event": "evidence_added",
                    "version": result.version,
                    "latencies_ms": latencies,
                    "auto_approved": auto_count,
                    "flagged": flagged_count,
                    "status": result.status,
                })
            )
            return result


reconciliation_service = ReconciliationService()
