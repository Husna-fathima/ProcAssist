from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ExtractedLineItem(BaseModel):
    """Single row extracted from a Delivery Note / Commercial Invoice image."""
    row_id: int = Field(..., description="1-based row number on the delivery note.")
    sku: Optional[str] = Field(None, description="SKU or item code if visible.")
    description: str = Field(..., description="Item description from the document.")
    unit: Optional[str] = Field(None, description="Unit of measure (e.g., Carton, Piece, Bag).")
    ordered_qty: float = Field(..., ge=0.0, description="Quantity originally ordered on the document.")
    document_received_qty: Optional[float] = Field(
        None, ge=0.0,
        description="Quantity physically recorded as delivered/received on the document, if present.",
    )
    unit_price: Optional[float] = Field(None, ge=0.0, description="Unit price printed on the document.")
    visual_confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="Model confidence (0-1) in reading this row clearly from the image.",
    )


class DeliveryNoteExtraction(BaseModel):
    """Structured table extracted from the Delivery Note image."""
    vendor_name: Optional[str] = Field(None, description="Supplier/vendor name if visible.")
    document_number: Optional[str] = Field(None, description="Delivery Note or Invoice number.")
    currency: str = Field("QAR", description="Currency code.")
    items: List[ExtractedLineItem] = Field(default_factory=list)


class VoiceMutation(BaseModel):
    """A single row-level mutation or instruction extracted from voice + text."""
    row_id: int = Field(..., description="Target 1-based row_id in the extracted Delivery Note.")
    sku: Optional[str] = Field(None, description="Matched SKU if identified.")
    quantity_mentioned: bool = Field(
        False,
        description="True when the speaker attempted to report or change the received quantity.",
    )
    reference_ambiguous: bool = Field(
        False,
        description="True when the spoken/text item reference could match multiple rows on the delivery note.",
    )
    received_qty: Optional[float] = Field(
        None, ge=0.0,
        description=(
            "Site-reported received quantity. Must be null if the spoken quantity is "
            "acoustically ambiguous or unresolved."
        ),
    )
    damaged_units: float = Field(
        0.0, ge=0.0,
        description="Number of damaged product units/boxes/cartons to deduct at unit price.",
    )
    damaged_pallets: float = Field(
        0.0, ge=0.0,
        description="Number of damaged shipping pallets subject to contractual pallet deduction.",
    )
    apply_revised_price: bool = Field(
        False, description="True if speaker/text requested using the latest/revised price."
    )
    candidate_numbers: List[float] = Field(
        default_factory=list,
        description="All plausible candidate numbers if acoustic ambiguity exists (e.g. [13, 30]).",
    )
    acoustic_confidence: float = Field(
        1.0, ge=0.0, le=1.0,
        description="Confidence in the spoken numbers/reference (lower if noisy or ambiguous).",
    )
    reasoning: str = Field(..., description="Brief explanation of how speech/text mapped to this row.")


class CrossModalPlan(BaseModel):
    """Structured output from the cross-modal entity-linking & disambiguation step."""
    approve_unmentioned_rows: bool = Field(
        False,
        description="True only when explicit approval of unmentioned rows is stated (e.g. 'approve all except...').",
    )
    global_apply_revised_price: bool = Field(
        False,
        description="True if user said 'use new unit price from yesterday' for the whole invoice.",
    )
    mutations: List[VoiceMutation] = Field(default_factory=list)


class ReconciledRow(BaseModel):
    """Final per-row reconciliation state after deterministic rules & confidence routing."""
    row_id: int
    sku: Optional[str] = None
    description: str
    ordered_qty: float
    document_received_qty: Optional[float] = None
    received_qty: Optional[float] = None
    damaged_units: float = 0.0
    damaged_pallets: float = 0.0
    accepted_qty: Optional[float] = None
    candidate_numbers: List[float] = Field(default_factory=list)
    invoice_unit_price: Optional[float] = None
    policy_unit_price: Optional[float] = None
    reconciled_unit_price: Optional[float] = None
    line_total: Optional[float] = None
    visual_confidence: float = 1.0
    acoustic_confidence: Optional[float] = None
    overall_confidence: float = 1.0
    status: Literal["auto_approved", "flagged_for_review", "human_approved"] = "auto_approved"
    priority: Literal["HIGH", "MEDIUM", "LOW"] = "LOW"
    flag_reasons: List[str] = Field(default_factory=list)
    notes: Optional[str] = None


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ReconciliationResult(BaseModel):
    """Full response returned by /api/reconcile and /api/reconcile/{session_id}."""
    session_id: str
    version: int = 1
    vendor_name: Optional[str] = None
    document_number: Optional[str] = None
    currency: str = "QAR"
    transcript: Optional[str] = None
    follow_up_text: Optional[str] = None
    policy_citations: List[str] = Field(default_factory=list)
    rows: List[ReconciledRow] = Field(default_factory=list)
    auto_approved_count: int = 0
    flagged_count: int = 0
    status: Literal["awaiting_evidence", "completed", "needs_review", "committed"] = "needs_review"
    stage_latencies_ms: Dict[str, float] = Field(default_factory=dict)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float = 0.0


class RowOverride(BaseModel):
    """Supervisor edit for a flagged row during 1-click approval."""
    row_id: int
    received_qty: Optional[float] = None
    reconciled_unit_price: Optional[float] = None
    damaged_units: Optional[float] = None
    damaged_pallets: Optional[float] = None
    notes: Optional[str] = None


class ApprovalRequest(BaseModel):
    """Payload for POST /api/reconcile/{session_id}/approve."""
    supervisor_name: str = "Supervisor"
    overrides: List[RowOverride] = Field(default_factory=list)
    send_supplier_email: bool = False
    supplier_email: Optional[str] = None


class ApprovalResponse(BaseModel):
    session_id: str
    grn_id: str
    committed_rows: int
    human_overrides_applied: int
    email_status: str
