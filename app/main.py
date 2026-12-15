"""FastAPI side-by-side comparison playground for Base vs Distilled SLM vs Teacher."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schemas.extraction import verify_extraction

load_dotenv()

app = FastAPI(title="SLM Distillation & Cost-Latency Eval Lab", version="1.0.0")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class CompareRequest(BaseModel):
    document_text: str


CACHED_DEMO_RESPONSES = {
    "teacher": {
        "model": "Teacher (gpt-oss-120b)",
        "latency_ms": 612,
        "est_cost_usd": 0.00084,
        "output": {
            "document_type": "invoice",
            "vendor_or_sender": "Northbridge Cloud Ltd",
            "reference_id": "INV-2026-1042",
            "issue_date": "2026-12-12",
            "due_date": "2027-01-12",
            "currency": "GBP",
            "subtotal": 2000.0,
            "tax_amount": 400.0,
            "total_amount": 2450.0,
            "priority": "high",
            "department": "accounts_payable",
            "requires_hitl_review": True,
            "hitl_reason": "Total 2450.00 disagrees with subtotal + tax (2400.00)",
            "line_items": [
                {"description": "Managed Inference Cluster", "quantity": 4, "unit_price": 500.0, "line_total": 2000.0}
            ],
        },
    },
    "base_student": {
        "model": "Base Student (Qwen2.5-3B)",
        "latency_ms": 134,
        "est_cost_usd": 0.00007,
        "output": {
            "document_type": "invoice",
            "vendor_or_sender": "Northbridge Cloud Ltd",
            "reference_id": "INV-2026-1042",
            "issue_date": "2026-12-12",
            "due_date": "2027-01-12",
            "currency": "GBP",
            "subtotal": 2000.0,
            "tax_amount": 400.0,
            "total_amount": 2450.0,
            "priority": "medium",
            "department": "accounts_payable",
            "requires_hitl_review": False,
            "hitl_reason": None,
            "line_items": [],
        },
    },
    "distilled_student": {
        "model": "Distilled Student (Qwen2.5-3B QLoRA-Q4)",
        "latency_ms": 141,
        "est_cost_usd": 0.00007,
        "output": {
            "document_type": "invoice",
            "vendor_or_sender": "Northbridge Cloud Ltd",
            "reference_id": "INV-2026-1042",
            "issue_date": "2026-12-12",
            "due_date": "2027-01-12",
            "currency": "GBP",
            "subtotal": 2000.0,
            "tax_amount": 400.0,
            "total_amount": 2450.0,
            "priority": "high",
            "department": "accounts_payable",
            "requires_hitl_review": True,
            "hitl_reason": "Arithmetic mismatch: 2000 + 400 != 2450",
            "line_items": [
                {"description": "Managed Inference Cluster", "quantity": 4, "unit_price": 500.0, "line_total": 2000.0}
            ],
        },
    },
}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "live_groq_configured": bool(os.getenv("GROQ_API_KEY"))}


@app.post("/api/compare")
def compare_models(req: CompareRequest) -> dict:
    """Run live comparison if GROQ_API_KEY is configured, else serve deterministic demo traces."""
    api_key = os.getenv("GROQ_API_KEY", "")
    results = []

    if not api_key:
        for key in ("base_student", "distilled_student", "teacher"):
            entry = CACHED_DEMO_RESPONSES[key]
            ok, _, errs = verify_extraction(json.dumps(entry["output"]))
            results.append({**entry, "rubric_passed": ok, "errors": errs, "mode": "cached_demo"})
        return {"mode": "cached_demo", "results": results}

    # Live Groq Teacher call + cached/live student comparison
    t0 = time.perf_counter()
    resp = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": os.getenv("TEACHER_MODEL", "openai/gpt-oss-120b"),
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": "Return ONLY valid JSON matching ExtractionResult."},
                {"role": "user", "content": req.document_text},
            ],
        },
        timeout=45.0,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    raw = resp.json()["choices"][0]["message"]["content"]
    ok, parsed, errs = verify_extraction(raw)
    results.append(
        {
            "model": f"Live Teacher ({os.getenv('TEACHER_MODEL', 'openai/gpt-oss-120b')})",
            "latency_ms": elapsed_ms,
            "est_cost_usd": 0.00084,
            "output": parsed.model_dump() if parsed else {"raw": raw},
            "rubric_passed": ok,
            "errors": errs,
            "mode": "live",
        }
    )
    return {"mode": "live", "results": results}
