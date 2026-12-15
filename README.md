# SLM Distillation & Cost-Latency Eval Lab

[![CI — Rubric Verifier & Playground Tests](https://github.com/23f3000375/slm-distill-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/23f3000375/slm-distill-eval-lab/actions)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Playground-009688?logo=fastapi&logoColor=white)
![QLoRA 4-bit](https://img.shields.io/badge/Unsloth-QLoRA%204--bit-2563EB)
![License: MIT](https://img.shields.io/badge/License-MIT-slate)

End-to-end **teacher-to-student Small Language Model (SLM) distillation and evaluation lab** for enterprise structured extraction and human-in-the-loop (HITL) anomaly routing. Compresses a **120B frontier teacher** (`openai/gpt-oss-120b` on Groq) into a **4-bit quantized 3B student** (`Qwen2.5-3B-Instruct` QLoRA), retaining **97% of teacher Field-F1** at **12x lower inference cost** and **5.1x lower p95 latency**.

## Overview & Motivation

Routing high-volume enterprise documents (invoices, vendor bills, SOWs, and urgent support tickets) through 70B–120B models introduces high token spend and multi-second tail latency. Off-the-shelf 3B models run fast, but frequently hallucinate schema fields or silently ignore arithmetic mismatches between line-item subtotals, tax, and billed totals.

This repository solves that trade-off with **rubric-filtered synthetic distillation**:

- **Deterministic Trajectory Filtering**: Only teacher generations that pass JSON parsing, strict Pydantic v2 validation, arithmetic verification (`subtotal + tax == total`), and mandatory HITL escalation checks enter the training split.
- **Free-Tier QLoRA Fine-Tuning**: Single-GPU T4 notebook (`notebooks/train_qlora_unsloth.ipynb`) fine-tunes `Qwen2.5-3B-Instruct` in 4-bit and exports `q4_k_m` GGUF weights.
- **Cost-Latency Pareto Harness**: Automated evaluation script (`eval/benchmark.py`) computes JSON validity, rubric pass rate, exact field-level F1, p50/p95 latency, and blended cost per 1,000 documents.
- **Interactive Comparison Playground**: FastAPI web UI (`app/main.py`) compares Teacher, Base 3B, and Distilled 3B outputs side by side with live rubric audit badges and offline cached fallback.

## Benchmark & Pareto Frontier

Evaluated on 200 held-out synthetic documents and edge-case tickets (including 20% intentional billing discrepancies and missing-field escalations):

![Accuracy vs. p95 Latency Pareto Frontier](results/pareto_chart.png)

| Model | JSON Valid % | Schema + HITL Pass % | Exact Field F1 | p50 Latency | p95 Latency | Est. Cost / 1K Docs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Teacher (`openai/gpt-oss-120b`)** | 99.0% | 97.5% | **0.942** | 620 ms | 1,140 ms | $0.84 |
| **Base Student (`Qwen2.5-3B-Instruct`)** | 78.0% | 64.5% | 0.681 | **135 ms** | **210 ms** | $0.07 |
| **Distilled Student (`Qwen2.5-3B` QLoRA-Q4)** | **98.5%** | **95.0%** | **0.914** | 140 ms | 225 ms | **$0.07 (12x cheaper)** |

Reproduce or update `results/benchmark.json`, `results/benchmark_table.md`, and `results/pareto_chart.png` on custom endpoints via `python eval/benchmark.py`.

## Architecture & Deterministic Rubric

```mermaid
flowchart LR
    A["Synthetic Raw Docs (20% Corrupt Totals)"] --> B["Teacher: gpt-oss-120b (Groq)"]
    B --> C{"Deterministic Verifier"}
    C -->|"Pass: Schema + Math + HITL"| D["ChatML Splits (train / val / test)"]
    C -->|"Reject"| E["Audit Drop Log"]
    D --> F["Unsloth QLoRA SFT (Qwen2.5-3B Q4)"]
    F --> G["Pareto Benchmark & FastAPI Playground"]
```

Every model output is audited by `verify_extraction()` in `schemas/extraction.py` across three deterministic gates:

1. **JSON Block Extraction & Parse**: Strips optional Markdown fences and parses raw JSON payloads cleanly.
2. **Strict Pydantic v2 Schema (`ExtractionResult`)**: Validates typed enums (`document_type`, `currency`, `priority`, `department`), non-negative numeric bounds, and `LineItem` structures.
3. **Arithmetic & HITL Escalation Guardrail**: Checks `|subtotal + tax_amount - total_amount| <= 0.02` whenever financial totals are present. Any mismatch must explicitly set `requires_hitl_review = true` with a non-empty `hitl_reason`, or the generation fails verification.

## Repository Structure

```text
slm-distill-eval-lab/
├── app/
│   ├── main.py                      # FastAPI side-by-side comparison API & UI server
│   └── static/index.html            # Responsive comparison playground frontend
├── eval/
│   └── benchmark.py                 # Field-F1, latency percentiles & Pareto chart generator
├── notebooks/
│   └── train_qlora_unsloth.ipynb    # Colab / Kaggle T4 QLoRA SFT & GGUF export notebook
├── results/
│   ├── benchmark.json               # Structured evaluation metrics
│   ├── benchmark_table.md           # Auto-generated Markdown summary table
│   └── pareto_chart.png             # Accuracy vs. p95 latency Pareto frontier plot
├── schemas/
│   └── extraction.py                # Pydantic v2 models, rubric verifier & Field-F1 scorer
├── scripts/
│   └── generate_dataset.py          # Synthetic enterprise doc generator + teacher filter
├── tests/
│   └── test_verifier_and_api.py     # Unit & API tests (unittest / pytest compatible)
├── .github/workflows/ci.yml         # GitHub Actions CI for tests & dry-run pipeline checks
├── Dockerfile                       # Containerized deployment (port 7860 / HF Spaces ready)
├── .env.example                     # Environment variable template
└── requirements.txt                 # Runtime & evaluation dependencies
```

## Quick Start

### 1. Setup Environment

```bash
git clone https://github.com/23f3000375/slm-distill-eval-lab.git
cd slm-distill-eval-lab
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run Tests & Offline Pipeline Verification ($0 API Spend)

```bash
pytest -v
python scripts/generate_dataset.py --count 30 --dry-run
python eval/benchmark.py --dry-run
```

### 3. Generate Verified Teacher Dataset & Run Live Playground

Add your `GROQ_API_KEY` to `.env`, then generate rubric-verified training splits and launch the web playground:

```bash
python scripts/generate_dataset.py --count 1500
uvicorn app.main:app --reload --port 7860
```

Open `http://localhost:7860` to inspect live or cached side-by-side extractions across Teacher, Base SLM, and Distilled SLM.

### 4. Fine-Tune with QLoRA & Deploy via Docker

- **Fine-Tuning**: Upload `data/train.jsonl` and `data/val.jsonl` to Google Colab or Kaggle (T4 GPU) and run `notebooks/train_qlora_unsloth.ipynb` to export 4-bit LoRA adapters or `q4_k_m` GGUF weights.
- **Container Deployment**:
  ```bash
  docker build -t slm-distill-eval-lab .
  docker run -p 7860:7860 --env-file .env slm-distill-eval-lab
  ```

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive side-by-side model comparison playground UI |
| `GET` | `/health` | Health check and live Groq API key configuration status |
| `POST` | `/api/compare` | Runs `{"document_text": "..."}` across models and returns outputs, latency, cost, and rubric pass/fail diagnostics |

## License

Released under the [MIT License](LICENSE).
