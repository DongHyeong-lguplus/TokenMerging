# mm_mind2web_dev pilot (ref=generic_current)

| run | tasks/steps | Ele.Acc (step) | Op.F1 (step) | Step SR (step) | Step SR (task-macro ± SE) | Task SR ± SE | prompt tok | TTFT ms (med) | step ms (med) |
|---|---|---|---|---|---|---|---|---|---|
| axtree_only/qwen3vl_8b/run0 | 50/402 | 45.5 | 89.1 | 41.5 | 45.8 ± 2.9 | 2.0 ± 2.0 | 1121 | 102 | 323 |
| generic_current/qwen3vl_8b/run0 | 50/402 | 64.2 | 92.7 | 59.7 | 61.7 ± 3.0 | 12.0 ± 4.6 | 2003 | 256 | 548 |

- axtree_only/qwen3vl_8b/run0 − generic_current (task-macro, paired bootstrap 95% CI, 10000 resamples): Ele.Acc -0.162 [-0.211, -0.113], Step SR -0.159 [-0.209, -0.110]; 프롬프트 토큰 차이 중앙값 882.0

원본 로그: results/mm_mind2web_dev/axtree_only/qwen3vl_8b/run0/steps.jsonl, results/mm_mind2web_dev/generic_current/qwen3vl_8b/run0/steps.jsonl
