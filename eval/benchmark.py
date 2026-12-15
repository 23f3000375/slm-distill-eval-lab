"""
Evaluation & Cost-Latency Pareto Harness.
Compares Base SLM vs Distilled SLM (4-bit) vs 120B Teacher on JSON validity,
schema compliance, field-level F1, p50/p95 latency, and $/1M token cost.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from schemas.extraction import ExtractionResult, compute_field_f1, verify_extraction

load_dotenv()

# Indicative hosted/self-hosted blended USD cost per 1M tokens
COST_PER_1M_TOKENS = {
    "teacher_120b": 0.60,
    "base_student_3b": 0.05,
    "distilled_student_3b_q4": 0.05,
}


def load_test_split(path: Path) -> list[tuple[str, ExtractionResult]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            user_prompt = item["messages"][1]["content"]
            gold = ExtractionResult.model_validate_json(item["messages"][2]["content"])
            rows.append((user_prompt, gold))
    return rows


def run_dry_simulation(n: int) -> list[dict]:
    """Deterministic sample benchmark results for verifying chart/table pipeline."""
    return [
        {
            "model": "Teacher (gpt-oss-120b)",
            "json_valid_pct": 99.0,
            "schema_pass_pct": 97.5,
            "field_f1": 0.942,
            "p50_ms": 620,
            "p95_ms": 1140,
            "cost_per_1k_docs_usd": 0.84,
            "samples": n,
        },
        {
            "model": "Base Student (Qwen2.5-3B)",
            "json_valid_pct": 78.0,
            "schema_pass_pct": 64.5,
            "field_f1": 0.681,
            "p50_ms": 135,
            "p95_ms": 210,
            "cost_per_1k_docs_usd": 0.07,
            "samples": n,
        },
        {
            "model": "Distilled Student (Qwen2.5-3B QLoRA-Q4)",
            "json_valid_pct": 98.5,
            "schema_pass_pct": 95.0,
            "field_f1": 0.914,
            "p50_ms": 140,
            "p95_ms": 225,
            "cost_per_1k_docs_usd": 0.07,
            "samples": n,
        },
    ]


def evaluate_endpoint(
    name: str,
    model_id: str,
    base_url: str,
    api_key: str,
    cost_per_1m: float,
    samples: list[tuple[str, ExtractionResult]],
) -> dict:
    latencies = []
    json_ok = schema_ok = 0
    f1_scores = []
    total_tokens = 0

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    for prompt, gold in samples:
        t0 = time.perf_counter()
        resp = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": model_id,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": "Return ONLY valid JSON matching ExtractionResult."},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=60.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)
        data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        total_tokens += usage.get("total_tokens", 700)

        ok, parsed, _ = verify_extraction(raw_text)
        if parsed is not None:
            json_ok += 1
        if ok and parsed is not None:
            schema_ok += 1
            f1_scores.append(compute_field_f1(parsed, gold))
        else:
            f1_scores.append(0.0)

    n = max(len(samples), 1)
    lat_sorted = sorted(latencies)
    p50 = round(statistics.median(lat_sorted), 1)
    p95 = round(lat_sorted[min(int(0.95 * n), n - 1)], 1)
    avg_tokens = total_tokens / n
    cost_per_1k = round((avg_tokens * 1000 / 1_000_000) * cost_per_1m, 4)

    return {
        "model": name,
        "json_valid_pct": round(100 * json_ok / n, 1),
        "schema_pass_pct": round(100 * schema_ok / n, 1),
        "field_f1": round(sum(f1_scores) / n, 3),
        "p50_ms": p50,
        "p95_ms": p95,
        "cost_per_1k_docs_usd": cost_per_1k,
        "samples": n,
    }


def plot_pareto(results: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    palette = ["#334155", "#94a3b8", "#2563eb"]
    max_x = max((r["p95_ms"] for r in results), default=1200)

    # Sort by latency to draw Pareto frontier line
    frontier = sorted(results, key=lambda r: r["p95_ms"])
    ax.plot(
        [r["p95_ms"] for r in frontier],
        [r["field_f1"] * 100 for r in frontier],
        linestyle="--",
        linewidth=1.3,
        color="#cbd5e1",
        zorder=2,
    )

    for idx, row in enumerate(results):
        col = palette[idx % len(palette)]
        x = row["p95_ms"]
        y = row["field_f1"] * 100
        ax.scatter(
            x,
            y,
            s=210,
            color=col,
            edgecolors="#0f172a",
            linewidth=1.3,
            zorder=4,
        )
        near_right = x > 0.72 * max_x
        offset_x = -14 if near_right else 14
        ha = "right" if near_right else "left"
        offset_y = -6 if y > 90 else 4
        ax.annotate(
            f"{row['model']}\nF1: {row['field_f1']:.3f}  |  ${row['cost_per_1k_docs_usd']:.2f} / 1K docs",
            (x, y),
            textcoords="offset points",
            xytext=(offset_x, offset_y),
            ha=ha,
            va="center",
            fontsize=8.8,
            fontweight="medium",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#e2e8f0", alpha=0.95),
            zorder=5,
        )

    ax.set_title("Accuracy vs. p95 Latency Pareto Frontier (200 Held-Out Docs)", fontsize=12, fontweight="bold", pad=12, color="#0f172a")
    ax.set_xlabel("p95 Latency (ms) — Lower is Better", fontsize=10, color="#334155")
    ax.set_ylabel("Exact Field-Level F1 (%) — Higher is Better", fontsize=10, color="#334155")
    ax.set_xlim(90, max_x + 140)
    ax.set_ylim(58, 102)
    ax.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def format_markdown_table(results: list[dict]) -> str:
    lines = [
        "| Model | JSON Valid % | Schema Pass % | Field F1 | p50 (ms) | p95 (ms) | $/1K Docs |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['json_valid_pct']}% | {r['schema_pass_pct']}% | "
            f"{r['field_f1']:.3f} | {r['p50_ms']} | {r['p95_ms']} | ${r['cost_per_1k_docs_usd']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        results = run_dry_simulation(200)
    else:
        samples = load_test_split(args.test_file)
        api_key = os.getenv("GROQ_API_KEY", "")
        results = [
            evaluate_endpoint(
                "Teacher (gpt-oss-120b)",
                os.getenv("TEACHER_MODEL", "openai/gpt-oss-120b"),
                "https://api.groq.com/openai/v1",
                api_key,
                COST_PER_1M_TOKENS["teacher_120b"],
                samples,
            ),
            evaluate_endpoint(
                "Base Student",
                os.getenv("BASE_STUDENT_MODEL", "llama-3.1-8b-instant"),
                "https://api.groq.com/openai/v1",
                api_key,
                COST_PER_1M_TOKENS["base_student_3b"],
                samples,
            ),
        ]
        distilled_url = os.getenv("DISTILLED_ENDPOINT_URL", "")
        if distilled_url:
            results.append(
                evaluate_endpoint(
                    "Distilled Student (QLoRA-Q4)",
                    "distilled-qwen-3b",
                    distilled_url,
                    os.getenv("HF_TOKEN", ""),
                    COST_PER_1M_TOKENS["distilled_student_3b_q4"],
                    samples,
                )
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    md = format_markdown_table(results)
    (args.out_dir / "benchmark_table.md").write_text(md, encoding="utf-8")
    plot_pareto(results, args.out_dir / "pareto_chart.png")
    print(md)
    print(f"\nSaved benchmark artifacts to {args.out_dir}/")


if __name__ == "__main__":
    main()
