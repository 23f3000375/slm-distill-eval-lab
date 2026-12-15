"""Unit tests for deterministic Pydantic/HITL rubric verifier and FastAPI playground (compatible with both unittest and pytest)."""

from __future__ import annotations

import json
import unittest
from fastapi.testclient import TestClient

from app.main import app
from schemas.extraction import ExtractionResult, compute_field_f1, verify_extraction


class TestVerifierAndPlayground(unittest.TestCase):
    def test_valid_invoice_passes_rubric(self) -> None:
        payload = {
            "document_type": "invoice",
            "vendor_or_sender": "Northbridge Cloud Ltd",
            "reference_id": "INV-2026-1042",
            "issue_date": "2026-12-12",
            "due_date": "2027-01-12",
            "currency": "GBP",
            "subtotal": 2000.0,
            "tax_amount": 400.0,
            "total_amount": 2400.0,
            "priority": "medium",
            "department": "accounts_payable",
            "requires_hitl_review": False,
            "hitl_reason": None,
            "line_items": [
                {"description": "Managed Inference Cluster", "quantity": 4, "unit_price": 500.0, "line_total": 2000.0}
            ],
        }
        ok, parsed, errors = verify_extraction(json.dumps(payload))
        self.assertTrue(ok)
        self.assertIsNotNone(parsed)
        self.assertEqual(errors, [])

    def test_unflagged_arithmetic_mismatch_fails_rubric(self) -> None:
        payload = {
            "document_type": "invoice",
            "vendor_or_sender": "Northbridge Cloud Ltd",
            "reference_id": "INV-2026-1042",
            "currency": "GBP",
            "subtotal": 2000.0,
            "tax_amount": 400.0,
            "total_amount": 2450.0,
            "priority": "medium",
            "department": "accounts_payable",
            "requires_hitl_review": False,
            "hitl_reason": None,
            "line_items": [],
        }
        ok, _, errors = verify_extraction(json.dumps(payload))
        self.assertFalse(ok)
        self.assertTrue(any("arithmetic_mismatch_unflagged" in e for e in errors))

    def test_field_f1_exact_match(self) -> None:
        sample = ExtractionResult(
            document_type="support_ticket",
            vendor_or_sender="ops@meridian.com",
            reference_id="SUP-2026-99",
            priority="urgent",
            department="engineering",
            requires_hitl_review=True,
            hitl_reason="Production webhook outage",
        )
        self.assertEqual(compute_field_f1(sample, sample), 1.0)

    def test_fastapi_playground_endpoints(self) -> None:
        client = TestClient(app)
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        res = client.post("/api/compare", json={"document_text": "Sample invoice text"})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertGreaterEqual(len(body["results"]), 1)


if __name__ == "__main__":
    unittest.main()
