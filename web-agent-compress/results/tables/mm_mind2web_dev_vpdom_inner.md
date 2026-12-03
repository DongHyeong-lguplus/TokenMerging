# mm_mind2web_dev_vpdom DOM 내부 축소와 FlashVID 이식

- 모델 qwen3vl_8b, run0, HF 백엔드, temperature 0. 조건 10개 × 402 step
- DOM 제거 대상(보호 줄의 `[bid] <tag>` 머리 제외) step 평균 546토큰, 그중 보호 안 된 줄의 `[bid] <tag attrs>` 머리 196토큰
- FlashVID: github.com/Fanziyang-v/FlashVID@983cce6을 이식(`src/wac/input/flashvid_ops.py`). 이미지 1장이라 프레임 간 tree 병합(TSTM)은 해당 없음 → ADTS(예산의 70%) + 나머지 DPC-kNN 군집 평균 병합. img_flashvid_full은 기본값(vision 25%×1.25, LLM 20층 앞 FastV 30%)
- DOM FlashVID: 2층 직전 DOM hidden state에 같은 ADTS+DPC-kNN 적용(attention = 1층 마지막 토큰 attention)
- 로그 스키마 검사: 통과
- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 402/402 step 액션 동일
- 지연은 첫 3 step 제외 중앙값, CI는 task 단위 paired bootstrap 10000회

## 1. 결과표

| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | LLM 입력 토큰 | 연산 후 토큰 | 시각 입력 → 최종 | 축소 ms | prefill ms | step ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| generic_current | 61.9 | 64.5 ± 3.1 | - | 66.2 | 100.0 | 3092 | 3092 | 880 → 880 | 0.0 | 323 | 594 |
| dom_markup_emb | 62.9 | 66.3 ± 3.2 | +1.8 [-0.1, +4.1] | 66.7 | 92.5 | 2896 | 2896 | 880 → 880 | 0.0 | 298 | 580 |
| dom_markup_text | 61.2 | 64.9 ± 3.1 | +0.3 [-1.9, +2.7] | 65.7 | 89.8 | 2894 | 2894 | 880 → 880 | 0.0 | 298 | 579 |
| dom_fastv_L2_k50 | 58.5 | 60.0 ± 3.4 | -4.5 [-8.5, -0.9] | 62.2 | 84.1 | 3092 | 2819 | 880 → 880 | 0.2 | 297 | 568 |
| dom_fastv_L2_k25 | 59.0 | 61.5 ± 3.2 | -3.0 [-6.5, +0.3] | 62.7 | 80.3 | 3092 | 2682 | 880 → 880 | 0.2 | 285 | 553 |
| dom_random_L2_k25 | 60.0 | 62.0 ± 3.2 | -2.6 [-5.9, +0.6] | 63.7 | 81.3 | 3092 | 2682 | 880 → 880 | 0.2 | 285 | 555 |
| dom_flashvid_L2_k25 | 61.4 | 63.5 ± 3.2 | -1.0 [-4.1, +1.7] | 65.4 | 85.6 | 3092 | 2682 | 880 → 880 | 3.9 | 288 | 565 |
| img_flashvid_v25 | 59.2 | 62.0 ± 3.1 | -2.5 [-5.9, +0.6] | 63.4 | 81.3 | 2432 | 2432 | 220 → 220 | 70.1 | 244 | 585 |
| img_flashvid_full | 59.5 | 62.2 ± 3.2 | -2.3 [-5.5, +0.4] | 63.7 | 84.1 | 2487 | 2295 | 275 → 83 | 70.1 | 242 | 583 |
| both_flashvid | 56.5 | 58.9 ± 3.3 | -5.7 [-10.7, -0.8] | 60.9 | 73.6 | 2432 | 2022 | 220 → 220 | 74.0 | 209 | 554 |

## 2. 직접 비교 (Step SR 차이, task paired bootstrap)

| A − B | Δ [95% CI] |
|---|---|
| dom_markup_emb − dom_markup_text | +1.5 [-0.8, +3.9] |
| dom_fastv_L2_k25 − dom_random_L2_k25 | -0.4 [-2.3, +1.4] |
| dom_flashvid_L2_k25 − dom_random_L2_k25 | +1.5 [-0.8, +3.8] |
| dom_flashvid_L2_k25 − dom_fastv_L2_k25 | +2.0 [-0.2, +4.1] |

## 3. 이미지 FlashVID vs 고정 예산 실험의 같은 25% 유지(시각 880 → 220, 임베딩 단계)

| 상대 (mm_mind2web_dev_vpdom_budget, drop_ratio 0.75) | 상대 Step SR | img_flashvid_v25 − 상대 [95% CI] |
|---|---|---|
| budget_ours | 58.0 | +1.1 [-1.7, +4.6] |
| budget_ssp_like | 60.0 | -0.9 [-3.6, +2.0] |
| budget_fastv | 57.5 | +2.2 [-0.7, +5.3] |
| budget_random | 59.5 | +0.8 [-2.2, +4.5] |
