# Qwen2.5 1.5B Instruct with llama.cpp b13382

GitHub-hosted runner, 4 virtual CPUs, 17 December 2026. Each section ran once, in its own job. The processor was an AMD EPYC 7763 for the first two and an EPYC 9V74 for the third, so compare numbers only inside one table.

## Quantisation

Writing speed: median of 8 prompts, 96 tokens each. Accuracy: 300 Vietnamese requests, 18 classes. "Became wrong / right" compares with fp16.

| Model file | Size | Peak memory | Reading, tokens/s | Writing, tokens/s | Accuracy | Same answer as the first | Became wrong / right |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 3395 MiB | 3584 MiB | 26 | 10.7 | 52.7% | 100.0% | 0 / 0 |
| q8_0 | 1807 MiB | 1997 MiB | 54 | 19.8 | 52.3% | 97.3% | 1 / 0 |
| q5_k_m | 1226 MiB | 1420 MiB | 79 | 22.8 | 48.3% | 87.0% | 14 / 1 |
| q4_k_m | 1066 MiB | 1857 MiB | 73 | 30.1 | 46.7% | 77.7% | 23 / 5 |
| q3_k_m | 882 MiB | 1313 MiB | 78 | 26.4 | 44.0% | 61.7% | 44 / 18 |
| q2_k | 718 MiB | 915 MiB | 80 | 31.1 | 19.0% | 29.0% | 105 / 4 |

## Reusing the shared prompt

| Shared prompt | Tokens computed per request | Median wait for the first token | p95 |
|---|---:|---:|---:|
| Computed again every time | 186 | 2590 ms | 3206 ms |
| Reused | 16 | 297 ms | 467 ms |

## Answering requests together

8 clients, 32 requests, 64 tokens each, Q4_K_M.

| Requests together | Total tokens/s | Median time | p95 time | Tokens/s seen by one request |
|---|---:|---:|---:|---:|
| 1 | 22.3 | 23.0 s | 23.3 s | 29.7 |
| 2 | 23.7 | 21.5 s | 21.9 s | 13.7 |
| 4 | 26.0 | 19.6 s | 20.3 s | 8.3 |
| 8 | 22.7 | 22.6 s | 22.7 s | 3.7 |
