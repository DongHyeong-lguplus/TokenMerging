# mm_mind2web_dev_vpdom 텍스트 쪽 중복 제거

- 모델 qwen3vl_8b, run0, HF 백엔드, temperature 0. 조건 7개 × 402 step
- 줄이는 대상은 프롬프트의 viewport DOM 구역뿐. 후보 목록(액션 공간)과 interactive element·후보의 줄은 지우지 않음
- 로그 스키마 검사: 통과
- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 402/402 step 액션 동일
- 지연은 첫 3 step 제외 중앙값. CI는 task 단위 paired bootstrap 10000회
- 원자료: `results/mm_mind2web_dev_vpdom_text/<조건>/qwen3vl_8b/run0/steps.jsonl`

## 0. viewport DOM 구성 (step 평균)

- DOM 줄 61.4개 / 1082 토큰 (전체 프롬프트 3092 토큰 중)
- 보호 줄(interactive·후보) 43.6개
- 스크린샷과 중복 판정된 줄 14.7개 / 240 토큰 (DOM 토큰의 22.2%)

## 1. 결과표

| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | 지운 DOM 토큰 | 지운 시각 토큰 | 프롬프트 토큰 | prefill ms | 축소 ms | step ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| generic_current | 61.9 | 64.5 ± 3.1 | - | 66.2 | 100.0 | 0 | 0 | 3092 | 323 | 0.0 | 594 |
| text_dedup | 62.7 | 65.0 ± 3.0 | +0.5 [-1.2, +2.3] | 66.2 | 88.3 | 240 | 0 | 2852 | 294 | 29.8 | 602 |
| text_random | 61.7 | 64.5 ± 3.1 | -0.0 [-1.4, +1.5] | 65.7 | 89.3 | 247 | 0 | 2845 | 294 | 0.0 | 571 |
| complement | 63.2 | 65.0 ± 3.1 | +0.5 [-1.9, +2.7] | 66.4 | 87.3 | 239 | 40 | 2814 | 293 | 30.4 | 596 |
| complement_random | 62.2 | 64.5 ± 3.1 | +0.0 [-1.9, +1.9] | 66.2 | 88.1 | 247 | 40 | 2805 | 293 | 0.0 | 563 |
| text_and_overlap | 63.4 | 65.3 ± 3.0 | +0.8 [-1.5, +3.0] | 66.7 | 87.3 | 240 | 47 | 2805 | 293 | 29.8 | 593 |
| dom_none | 59.7 | 62.0 ± 3.0 | -2.6 [-6.4, +1.3] | 64.4 | 74.6 | 1082 | 0 | 2011 | 206 | 0.0 | 467 |

## 2. 조건 간 직접 비교 (Step SR 차이, task paired bootstrap)

| A − B | Δ [95% CI] |
|---|---|
| text_dedup − text_random | +0.5 [-0.5, +1.6] |
| complement − complement_random | +0.5 [-1.8, +2.6] |
| complement − text_and_overlap | -0.3 [-0.9, +0.0] |
| complement − text_dedup | -0.0 [-2.0, +1.9] |
| text_dedup − dom_none | +3.1 [-0.8, +6.9] |

## 3. 페이지 유형별 Step SR (step 평균)

| 유형 | step | 중복 DOM 토큰 비율 | generic_current | text_dedup | text_random | complement | complement_random | text_and_overlap | dom_none |
|---|---|---|---|---|---|---|---|---|---|
| body | 150 | 24.9% | 68.7 | 69.3 | 68.0 | 70.7 | 68.7 | 70.7 | 67.3 |
| form | 124 | 17.1% | 54.8 | 58.1 | 55.6 | 58.1 | 57.3 | 58.9 | 50.0 |
| table | 34 | 21.7% | 67.6 | 61.8 | 64.7 | 61.8 | 64.7 | 61.8 | 64.7 |
| image | 94 | 24.6% | 58.5 | 58.5 | 58.5 | 58.5 | 57.4 | 58.5 | 58.5 |
