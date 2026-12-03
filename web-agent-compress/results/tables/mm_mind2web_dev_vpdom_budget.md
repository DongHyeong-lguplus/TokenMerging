# mm_mind2web_dev_vpdom 고정 예산 패치 제거

- 모델 qwen3vl_8b, run0, HF 백엔드, temperature 0. 조건 17개 × 402 step. drop_ratio = 전체 시각 토큰 중 지운 비율(임베딩 단계, FastV만 layer 2 전)
- 로그 스키마·제거 개수 검사: 통과
- 기준(generic_current) 재현성: 비율 실험 run과 402/402 step 액션 동일 (results/mm_mind2web_dev_vpdom/generic_current/qwen3vl_8b/run0/steps.jsonl)
- 지연 통계는 첫 3 step 제외. CI는 task 단위 paired bootstrap 10000회
- 원자료: `results/mm_mind2web_dev_vpdom_budget/<조건>/qwen3vl_8b/run0/steps.jsonl`

## 1. 결과표

| 방법 | drop_ratio | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ task 평균 vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | 남은 시각 토큰 | 프롬프트 토큰 | prefill ms | 축소 ms | step ms (중앙값) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| generic_current | - | 61.9 | 64.5 ± 3.1 | - | 66.2 | 100.0 | 880 | 3092 | 324 | 0.0 | 594 |
| dedup_overlap_linkaware | 1.0 | 60.9 | 63.0 ± 3.1 | -1.5 [-4.4, +0.9] | 65.2 | 93.5 | 824 | 3036 | 315 | 37.1 | 627 |
| budget_ours | 0.25 | 60.9 | 64.2 ± 3.1 | -0.4 [-3.2, +2.2] | 65.2 | 91.0 | 660 | 2872 | 296 | 30.1 | 601 |
| budget_ours_linkaware | 0.25 | 60.4 | 63.6 ± 3.1 | -0.9 [-3.7, +1.5] | 64.7 | 91.3 | 660 | 2872 | 296 | 37.2 | 606 |
| budget_ssp_like | 0.25 | 62.2 | 64.8 ± 3.2 | +0.2 [-2.6, +2.7] | 66.4 | 92.0 | 660 | 2872 | 296 | 29.9 | 600 |
| budget_fastv | 0.25 | 60.7 | 63.2 ± 3.0 | -1.4 [-4.0, +0.8] | 64.7 | 90.8 | 660 | 2872 | 298 | 0.0 | 573 |
| budget_random | 0.25 | 61.9 | 64.5 ± 3.1 | -0.0 [-2.1, +1.9] | 65.4 | 90.0 | 660 | 2872 | 296 | 0.0 | 572 |
| budget_ours | 0.5 | 60.4 | 62.3 ± 3.1 | -2.2 [-5.6, +0.9] | 64.7 | 85.6 | 440 | 2652 | 265 | 30.2 | 574 |
| budget_ours_linkaware | 0.5 | 59.7 | 62.0 ± 3.1 | -2.6 [-5.9, +0.4] | 63.9 | 85.6 | 440 | 2652 | 265 | 37.2 | 580 |
| budget_ssp_like | 0.5 | 60.4 | 62.8 ± 3.1 | -1.8 [-4.8, +0.9] | 64.2 | 87.8 | 440 | 2652 | 265 | 29.9 | 574 |
| budget_fastv | 0.5 | 60.7 | 62.9 ± 3.0 | -1.6 [-4.7, +1.1] | 64.2 | 86.8 | 440 | 2652 | 269 | 0.0 | 547 |
| budget_random | 0.5 | 60.9 | 62.6 ± 3.1 | -2.0 [-5.2, +0.8] | 64.7 | 87.3 | 440 | 2652 | 265 | 0.0 | 544 |
| budget_ours | 0.75 | 58.0 | 61.0 ± 3.3 | -3.6 [-8.3, +0.9] | 61.9 | 76.6 | 220 | 2432 | 244 | 30.2 | 544 |
| budget_ours_linkaware | 0.75 | 58.0 | 60.8 ± 3.4 | -3.8 [-8.4, +0.5] | 61.7 | 76.6 | 220 | 2432 | 244 | 37.2 | 550 |
| budget_ssp_like | 0.75 | 60.0 | 62.9 ± 3.0 | -1.6 [-5.6, +2.1] | 63.9 | 81.1 | 220 | 2432 | 244 | 29.9 | 544 |
| budget_fastv | 0.75 | 57.5 | 59.8 ± 3.1 | -4.7 [-8.3, -1.5] | 61.9 | 81.6 | 220 | 2432 | 249 | 0.0 | 519 |
| budget_random | 0.75 | 59.5 | 61.2 ± 3.2 | -3.3 [-7.9, +0.6] | 63.2 | 81.6 | 220 | 2432 | 244 | 0.0 | 515 |

## 2. 같은 예산에서 ours와 비교 (Step SR 차이, ours − 상대, task paired bootstrap)

| drop_ratio | 상대 | Δ [95% CI] |
|---|---|---|
| 0.25 | budget_ours vs budget_ours_linkaware | +0.6 [-0.7, +1.9] |
| 0.25 | budget_ours vs budget_ssp_like | -0.6 [-2.5, +1.3] |
| 0.25 | budget_ours vs budget_fastv | +1.0 [-0.7, +2.7] |
| 0.25 | budget_ours vs budget_random | -0.3 [-3.5, +2.5] |
| 0.25 | budget_ours_linkaware vs budget_ssp_like | -1.2 [-3.2, +0.8] |
| 0.25 | budget_ours_linkaware vs budget_fastv | +0.4 [-1.6, +2.5] |
| 0.25 | budget_ours_linkaware vs budget_random | -0.9 [-4.2, +2.1] |
| 0.5 | budget_ours vs budget_ours_linkaware | +0.4 [-0.3, +1.4] |
| 0.5 | budget_ours vs budget_ssp_like | -0.4 [-2.8, +1.8] |
| 0.5 | budget_ours vs budget_fastv | -0.6 [-3.5, +2.2] |
| 0.5 | budget_ours vs budget_random | -0.2 [-3.0, +2.6] |
| 0.5 | budget_ours_linkaware vs budget_ssp_like | -0.8 [-3.2, +1.5] |
| 0.5 | budget_ours_linkaware vs budget_fastv | -1.0 [-3.9, +1.9] |
| 0.5 | budget_ours_linkaware vs budget_random | -0.6 [-3.3, +2.2] |
| 0.75 | budget_ours vs budget_ours_linkaware | +0.2 [-0.3, +0.9] |
| 0.75 | budget_ours vs budget_ssp_like | -2.0 [-5.0, +1.0] |
| 0.75 | budget_ours vs budget_fastv | +1.2 [-2.6, +5.1] |
| 0.75 | budget_ours vs budget_random | -0.2 [-3.1, +2.8] |
| 0.75 | budget_ours_linkaware vs budget_ssp_like | -2.1 [-5.1, +0.7] |
| 0.75 | budget_ours_linkaware vs budget_fastv | +1.0 [-2.7, +4.8] |
| 0.75 | budget_ours_linkaware vs budget_random | -0.4 [-3.2, +2.6] |

## 3. 링크 색 처리(link-aware)에 따른 판정 분포 (전체 시각 토큰 대비 %)

| 판정 | 기본 | link-aware |
|---|---|---|
| always_keep | 19.9 | 19.9 |
| visual_mismatch | 8.8 | 8.8 |
| visual_signal | 18.9 | 17.8 |
| representative | 2.2 | 2.3 |
| overlap | 5.3 | 6.4 |
| text_not_in_dom | 2.2 | 2.2 |
| background | 26.6 | 26.6 |
| other | 16.1 | 16.1 |

## 4. 페이지 유형별 Step SR (step 평균)

| 유형 | step | drop_ratio | ref | ours | ours_linkaware | ssp_like | fastv | random |
|---|---|---|---|---|---|---|---|---|
| body | 150 | 0.25 | 68.7 | 68.0 | 66.7 | 68.0 | 67.3 | 68.0 |
| body | 150 | 0.5 | 68.7 | 65.3 | 64.7 | 64.7 | 67.3 | 64.7 |
| body | 150 | 0.75 | 68.7 | 61.3 | 60.7 | 63.3 | 62.7 | 64.0 |
| form | 124 | 0.25 | 54.8 | 54.8 | 53.2 | 56.5 | 54.8 | 57.3 |
| form | 124 | 0.5 | 54.8 | 55.6 | 54.0 | 54.8 | 54.0 | 57.3 |
| form | 124 | 0.75 | 54.8 | 54.8 | 55.6 | 54.8 | 49.2 | 54.0 |
| table | 34 | 0.25 | 67.6 | 61.8 | 64.7 | 67.6 | 61.8 | 64.7 |
| table | 34 | 0.5 | 67.6 | 70.6 | 70.6 | 70.6 | 67.6 | 73.5 |
| table | 34 | 0.75 | 67.6 | 67.6 | 67.6 | 73.5 | 70.6 | 64.7 |
| image | 94 | 0.25 | 58.5 | 57.4 | 58.5 | 58.5 | 57.4 | 57.4 |
| image | 94 | 0.5 | 58.5 | 55.3 | 55.3 | 57.4 | 56.4 | 55.3 |
| image | 94 | 0.75 | 58.5 | 53.2 | 53.2 | 56.4 | 55.3 | 57.4 |
