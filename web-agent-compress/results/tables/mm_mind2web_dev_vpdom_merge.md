# mm_mind2web_dev_vpdom DOM 토큰 병합(merging)

- 모델 qwen3vl_8b, run0, HF 백엔드, temperature 0. 조건 8개 × 402 step. 이미지는 그대로
- 병합 대상 = inner 실험과 같은 DOM 제거 대상(보호 줄의 `[bid] <tag>` 머리 제외), step 평균 546토큰
- dpc: 대상 전체를 DPC-kNN으로 군집화, 군집 평균을 군집 중심 토큰 위치에 둔다(FlashVID 병합, ADTS 선택 없음)
- line: DOM 줄마다 대상 토큰을 round(k·n)개 연속 조각으로 나눠 조각 평균을 조각의 마지막 토큰 위치에 둔다
- L0 = 입력 임베딩 단계, L2 = LLM 2층 직전 hidden state. k = 대상 토큰 중 남기는 비율
- markup_line_L2_k25: 보호 안 된 줄의 `[bid] <tag attrs>` 머리를 임베딩 단계에서 지우고(dom_markup_emb), 남은 토큰을 2층 앞에서 줄마다 원래 길이의 25% 개수로 line 병합
- 로그 스키마 검사: 통과
- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 402/402 step 액션 동일
- 지연은 첫 3 step 제외 중앙값, CI는 task 단위 paired bootstrap 10000회

## 1. 결과표

| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | LLM 입력 토큰 | 연산 후 토큰 | 축소 ms | prefill ms | step ms |
|---|---|---|---|---|---|---|---|---|---|---|
| generic_current | 61.9 | 64.5 ± 3.1 | - | 66.2 | 100.0 | 3092 | 3092 | 0.0 | 323 | 594 |
| dom_dpc_L0_k25 | 59.7 | 62.0 ± 3.2 | -2.5 [-5.7, +0.4] | 63.7 | 80.3 | 2682 | 2682 | 7.2 | 281 | 561 |
| dom_dpc_L2_k25 | 60.2 | 63.1 ± 3.2 | -1.4 [-4.7, +1.6] | 64.4 | 84.8 | 3092 | 2682 | 13.5 | 295 | 586 |
| dom_dpc_L2_k50 | 60.2 | 62.6 ± 3.2 | -2.0 [-4.7, +0.3] | 63.9 | 86.1 | 3092 | 2819 | 26.2 | 323 | 624 |
| dom_line_L0_k25 | 60.0 | 62.4 ± 3.2 | -2.2 [-5.2, +0.5] | 63.9 | 79.9 | 2693 | 2693 | 7.8 | 283 | 563 |
| dom_line_L2_k25 | 60.4 | 62.5 ± 3.2 | -2.0 [-5.3, +1.0] | 64.4 | 82.1 | 3092 | 2693 | 14.6 | 299 | 586 |
| dom_line_L2_k50 | 60.4 | 63.2 ± 3.2 | -1.3 [-4.2, +1.1] | 64.4 | 85.6 | 3092 | 2824 | 26.6 | 324 | 623 |
| markup_line_L2_k25 | 60.4 | 63.1 ± 3.2 | -1.5 [-4.7, +1.5] | 64.4 | 81.8 | 2896 | 2685 | 13.6 | 297 | 583 |

## 2. 병합 조건끼리 (Step SR 차이, task paired bootstrap)

| A − B | Δ [95% CI] |
|---|---|
| dom_line_L2_k25 − dom_dpc_L2_k25 | -0.6 [-2.7, +1.2] |
| dom_line_L0_k25 − dom_dpc_L0_k25 | +0.3 [-1.4, +2.2] |
| dom_line_L2_k25 − dom_line_L0_k25 | +0.2 [-2.7, +3.0] |
| dom_dpc_L2_k25 − dom_dpc_L0_k25 | +1.1 [-1.5, +3.8] |
| dom_line_L2_k50 − dom_line_L2_k25 | +0.7 [-2.3, +4.1] |
| dom_dpc_L2_k50 − dom_dpc_L2_k25 | -0.5 [-2.5, +1.2] |

## 3. 병합 vs 선택·삭제 (`mm_mind2web_dev_vpdom_inner`, 같은 프롬프트·같은 대상)

| 병합 조건 | 상대 (inner) | 상대 Step SR | 병합 − 상대 [95% CI] |
|---|---|---|---|
| dom_line_L2_k25 | dom_random_L2_k25 | 60.0 | +0.6 [-2.3, +3.2] |
| dom_line_L2_k25 | dom_fastv_L2_k25 | 59.0 | +1.0 [-1.7, +3.6] |
| dom_line_L2_k25 | dom_flashvid_L2_k25 | 61.4 | -1.0 [-2.9, +0.6] |
| dom_line_L2_k25 | dom_markup_emb | 62.9 | -3.8 [-7.2, -0.9] |
| dom_dpc_L2_k25 | dom_random_L2_k25 | 60.0 | +1.2 [-1.3, +3.7] |
| dom_dpc_L2_k25 | dom_fastv_L2_k25 | 59.0 | +1.6 [-0.8, +4.0] |
| dom_dpc_L2_k25 | dom_flashvid_L2_k25 | 61.4 | -0.4 [-2.0, +1.3] |
| dom_dpc_L2_k25 | dom_markup_emb | 62.9 | -3.2 [-6.3, -0.5] |
| markup_line_L2_k25 | dom_random_L2_k25 | 60.0 | +1.1 [-1.4, +3.6] |
| markup_line_L2_k25 | dom_fastv_L2_k25 | 59.0 | +1.5 [-0.4, +3.5] |
| markup_line_L2_k25 | dom_flashvid_L2_k25 | 61.4 | -0.5 [-2.0, +1.2] |
| markup_line_L2_k25 | dom_markup_emb | 62.9 | -3.3 [-6.7, -0.3] |
