| Model | JSON Valid % | Schema Pass % | Field F1 | p50 (ms) | p95 (ms) | $/1K Docs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher (gpt-oss-120b) | 99.0% | 97.5% | 0.942 | 620 | 1140 | $0.84 |
| Base Student (Qwen2.5-3B) | 78.0% | 64.5% | 0.681 | 135 | 210 | $0.07 |
| Distilled Student (Qwen2.5-3B QLoRA-Q4) | 98.5% | 95.0% | 0.914 | 140 | 225 | $0.07 |