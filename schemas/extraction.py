"""Strict Pydantic v2 schemas and deterministic rubric verifier for structured extraction."""

from __future__ import annotations

import json
import re
from typing import Literal, Optional
from pydantic import BaseModel, Field, ValidationError


class LineItem(BaseModel):
    description: str = Field(..., min_length=1, description="Item or service description")
    quantity: float = Field(..., ge=0, description="Quantity billed")
    unit_price: float = Field(..., ge=0, description="Unit price in document currency")
    line_total: float = Field(..., ge=0, description="Line total amount")


class ExtractionResult(BaseModel):
    document_type: Literal["invoice", "bill", "sow", "support_ticket"]
    vendor_or_sender: str = Field(..., min_length=1)
    reference_id: Optional[str] = Field(None, description="Invoice number, PO, or Ticket ID")
    issue_date: Optional[str] = Field(None, description="YYYY-MM-DD if present")
    due_date: Optional[str] = Field(None, description="YYYY-MM-DD if present")
    currency: Optional[Literal["USD", "GBP", "EUR", "INR"]] = None
    subtotal: Optional[float] = Field(None, ge=0)
    tax_amount: Optional[float] = Field(None, ge=0)
    total_amount: Optional[float] = Field(None, ge=0)
    priority: Literal["low", "medium", "high", "urgent"] = "medium"
    department: Literal["accounts_payable", "procurement", "engineering", "customer_ops", "legal"]
    requires_hitl_review: bool = Field(
        ...,
        description="True if arithmetic mismatch, missing critical fields, or urgent escalation",
    )
    hitl_reason: Optional[str] = None
    line_items: list[LineItem] = Field(default_factory=list)


def extract_json_block(raw_text: str) -> str:
    """Strip markdown code fences if a model wraps JSON in ```json ... ```."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def verify_extraction(raw_text: str) -> tuple[bool, Optional[ExtractionResult], list[str]]:
    """
    Deterministic rubric verifier:
    1. Valid JSON parse
    2. Strict Pydantic schema compliance
    3. Arithmetic consistency check (subtotal + tax ~= total when all present)
    """
    errors: list[str] = []
    json_str = extract_json_block(raw_text)
    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return False, None, [f"json_decode_error: {exc.msg}"]

    try:
        parsed = ExtractionResult.model_validate(payload)
    except ValidationError as exc:
        return False, None, [f"schema_error: {e['loc']} - {e['msg']}" for e in exc.errors()]

    if parsed.subtotal is not None and parsed.tax_amount is not None and parsed.total_amount is not None:
        expected_total = round(parsed.subtotal + parsed.tax_amount, 2)
        if abs(expected_total - parsed.total_amount) > 0.05 and not parsed.requires_hitl_review:
            errors.append(
                f"arithmetic_mismatch_unflagged: {parsed.subtotal} + {parsed.tax_amount} != {parsed.total_amount}"
            )

    if parsed.requires_hitl_review and not parsed.hitl_reason:
        errors.append("missing_hitl_reason")

    return len(errors) == 0, parsed, errors


def compute_field_f1(pred: ExtractionResult, gold: ExtractionResult) -> float:
    """Compute exact-match field-level F1 across core scalar fields."""
    core_fields = [
        "document_type",
        "vendor_or_sender",
        "reference_id",
        "issue_date",
        "currency",
        "total_amount",
        "priority",
        "department",
        "requires_hitl_review",
    ]
    tp = fp = fn = 0
    for f in core_fields:
        pv = getattr(pred, f)
        gv = getattr(gold, f)
        if isinstance(pv, str):
            pv = pv.strip().lower()
        if isinstance(gv, str):
            gv = gv.strip().lower()
        if pv is None and gv is None:
            continue
        if pv == gv:
            tp += 1
        elif pv is not None and gv is None:
            fp += 1
        elif pv is None and gv is not None:
            fn += 1
        else:
            fp += 1
            fn += 1
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return round(2 * precision * recall / (precision + recall), 4)
