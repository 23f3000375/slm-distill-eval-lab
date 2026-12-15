"""
Synthetic distillation dataset generator using Groq (openai/gpt-oss-120b) as teacher
with deterministic Pydantic + arithmetic rubric verification.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schemas.extraction import ExtractionResult, verify_extraction

load_dotenv()

SYSTEM_PROMPT = (
    "You are a precision enterprise document & ticket extraction engine. "
    "Return ONLY valid JSON matching the exact schema—no markdown, no commentary. "
    "Flag requires_hitl_review=true with a concise hitl_reason whenever totals conflict, "
    "critical identifiers are missing, or urgent SLA escalation is requested."
)

SCHEMA_HINT = json.dumps(ExtractionResult.model_json_schema(), indent=2)

VENDORS = [
    "Northbridge Cloud Ltd",
    "Meridian Logistics Pvt Ltd",
    "Apex Legal Partners",
    "Vertex Hardware Systems",
    "Harborview SaaS Inc",
    "Kaveri Data Infra",
]

CURRENCIES = ["USD", "GBP", "EUR", "INR"]


def make_synthetic_raw_doc(idx: int, rng: random.Random) -> str:
    """Create realistic raw enterprise texts including intentional edge cases."""
    kind = rng.choice(["invoice", "bill", "sow", "support_ticket"])
    vendor = rng.choice(VENDORS)
    curr = rng.choice(CURRENCIES)
    ref = f"{kind[:3].upper()}-2026-{1000 + idx}"

    if kind in ("invoice", "bill"):
        qty1, p1 = rng.randint(1, 10), rng.choice([120.0, 250.0, 499.0, 1500.0])
        qty2, p2 = rng.randint(1, 5), rng.choice([75.0, 300.0, 850.0])
        sub = round(qty1 * p1 + qty2 * p2, 2)
        tax = round(sub * rng.choice([0.05, 0.12, 0.18, 0.20]), 2)
        # 20% chance of intentional arithmetic discrepancy to test HITL flagging
        corrupt = rng.random() < 0.20
        total = round(sub + tax + (rng.choice([25.0, -40.0]) if corrupt else 0.0), 2)
        return (
            f"From: billing@{vendor.lower().replace(' ', '')}.com\n"
            f"Subject: {kind.title()} {ref} - Payment Due\n\n"
            f"Vendor: {vendor}\n"
            f"Reference: {ref}\n"
            f"Issue Date: 2026-12-{rng.randint(1, 14):02d} | Due Date: 2027-01-{rng.randint(5, 28):02d}\n"
            f"Currency: {curr}\n"
            f"Items:\n"
            f"1) Managed Inference Cluster ({qty1} x {p1}) = {qty1 * p1:.2f}\n"
            f"2) Priority Support Retainer ({qty2} x {p2}) = {qty2 * p2:.2f}\n"
            f"Subtotal: {sub:.2f} | Tax: {tax:.2f} | Total Due: {total:.2f}\n"
            f"Please post to Xero/Webexpenses after review."
        )
    if kind == "sow":
        val = rng.choice([4500.0, 12000.0, 28500.0])
        return (
            f"STATEMENT OF WORK ({ref})\n"
            f"Contractor: {vendor}\n"
            f"Effective: 2026-12-10 | Milestone Delivery: 2027-02-15\n"
            f"Scope: Phase-2 Document AI & ERP Sync Integration.\n"
            f"Fixed Fee: {curr} {val:.2f} (tax excluded; legal sign-off required before payout)."
        )
    urgent = rng.random() < 0.35
    return (
        f"Support Ticket {ref} [{'URGENT' if urgent else 'STANDARD'}]\n"
        f"Reporter: ops@{vendor.lower().replace(' ', '')}.com\n"
        f"Date: 2026-12-14\n"
        f"Message: {'Production webhook sync to Xero returning 502 since 08:00 UTC, blocking payroll.' if urgent else 'Requesting role access update for two new AP reviewers.'}"
    )


def call_teacher(raw_doc: str, api_key: str, model: str) -> str:
    """Call Groq OpenAI-compatible chat completions endpoint."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\nJSON Schema:\n{SCHEMA_HINT}"},
            {"role": "user", "content": raw_doc},
        ],
    }
    resp = httpx.post(url, headers=headers, json=payload, timeout=60.0)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def deterministic_offline_label(raw_doc: str) -> dict:
    """Offline fallback labeler for --dry-run testing without API spend."""
    lower = raw_doc.lower()
    if "statement of work" in lower:
        doc_type, dept, hitl, reason = "sow", "legal", True, "Legal sign-off required before payout"
    elif "support ticket" in lower:
        urgent = "urgent" in lower
        doc_type = "support_ticket"
        dept = "engineering" if urgent else "customer_ops"
        hitl = urgent
        reason = "Production 502 outage blocking payroll" if urgent else None
    else:
        doc_type = "bill" if "bill-" in lower else "invoice"
        dept = "accounts_payable"
        hitl, reason = False, None

    return {
        "document_type": doc_type,
        "vendor_or_sender": "Synthetic Vendor",
        "reference_id": "REF-DRY-RUN",
        "issue_date": "2026-12-14",
        "due_date": None,
        "currency": "USD" if doc_type != "support_ticket" else None,
        "subtotal": 1000.0 if doc_type in ("invoice", "bill") else None,
        "tax_amount": 100.0 if doc_type in ("invoice", "bill") else None,
        "total_amount": 1100.0 if doc_type in ("invoice", "bill") else None,
        "priority": "urgent" if hitl and doc_type == "support_ticket" else "medium",
        "department": dept,
        "requires_hitl_review": hitl,
        "hitl_reason": reason,
        "line_items": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100, help="Number of examples to generate")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--dry-run", action="store_true", help="Generate verified offline sample splits without calling Groq")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY", "")
    teacher_model = os.getenv("TEACHER_MODEL", "openai/gpt-oss-120b")
    if not args.dry_run and not api_key:
        raise SystemExit("Set GROQ_API_KEY in .env or pass --dry-run to test offline.")

    rng = random.Random(args.seed)
    accepted = []
    rejected = 0

    for i in range(args.count):
        raw_doc = make_synthetic_raw_doc(i, rng)
        if args.dry_run:
            raw_out = json.dumps(deterministic_offline_label(raw_doc))
        else:
            raw_out = call_teacher(raw_doc, api_key, teacher_model)
            time.sleep(0.35)  # gentle free-tier pacing

        ok, parsed, errs = verify_extraction(raw_out)
        if ok and parsed is not None:
            accepted.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": raw_doc},
                        {"role": "assistant", "content": parsed.model_dump_json()},
                    ]
                }
            )
        else:
            rejected += 1
            print(f"[REJECT #{i}] {errs}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = len(accepted)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    splits = {
        "train.jsonl": accepted[:n_train],
        "val.jsonl": accepted[n_train : n_train + n_val],
        "test.jsonl": accepted[n_train + n_val :],
    }
    for fname, rows in splits.items():
        with (args.out_dir / fname).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    rate = (n / max(args.count, 1)) * 100
    print(f"Done: {n}/{args.count} accepted ({rate:.1f}%), {rejected} rejected -> {args.out_dir}")


if __name__ == "__main__":
    main()
