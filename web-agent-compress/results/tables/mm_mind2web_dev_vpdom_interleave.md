# mm_mind2web_dev_vpdom 이미지 패치를 DOM 줄 사이에 넣기 (interleave)

- 모델 qwen3vl_8b, run0, HF 백엔드, temperature 0. 조건 6개 × 402 step
- 칸 배정: 칸 중심을 포함하는 가장 작은 DOM 줄 element. 배정 안 된 칸(residual)은 원래 자리(텍스트 앞) 이미지 블록
- M-RoPE: element 칸 묶음마다 get_rope_index의 이미지 규칙(시작 = 현재 텍스트 위치, 묶음 사각형 기준 (h, w), 끝나면 max(h, w)만큼 진행). 기준 조건은 수동 구성 = processor 결과(input_ids·position_ids·embeds)임을 매 step assert
- vision embedding 단계(interleave*): 전체 크롭을 한 번 인코딩한 패치 특징을 옮김. 입력 단계 crop(interleave_crop*): element 칸 사각형을 잘라 따로 인코딩(작은 crop 확대 방지, 칸 수 동일)
- 로그 스키마 검사: 통과
- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 402/402 step 액션 동일
- 칸 구성(step 평균): DOM 줄에 배정 402 / residual 478 (전체 880), 묶음 수 40.7
- 지연은 첫 3 step 제외 중앙값, CI는 task 단위 paired bootstrap 10000회

## 1. 결과표

| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | Op F1 | 형식 유효 | ref와 같은 액션 | 시각 토큰 | 프롬프트 토큰 | encoder ms | prefill ms | step ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| generic_current | 61.9 | 64.5 ± 3.1 | - | 66.2 | 91.9 | 99.5 | 100.0 | 880 | 3092 | 49 | 324 | 607 |
| interleave | 58.7 | 61.0 ± 3.1 | -3.5 [-7.1, -0.2] | 62.4 | 91.5 | 99.3 | 77.9 | 880 | 3218 | 49 | 343 | 625 |
| interleave_crop | 60.0 | 63.2 ± 3.1 | -1.3 [-4.6, +1.9] | 63.9 | 92.3 | 99.3 | 77.1 | 880 | 3218 | 84 | 342 | 660 |
| interleave_only | 54.0 | 56.7 ± 3.3 | -7.9 [-12.5, -3.6] | 58.2 | 91.5 | 99.0 | 70.9 | 402 | 2738 | 49 | 278 | 561 |
| interleave_crop_only | 52.7 | 54.7 ± 3.5 | -9.8 [-14.4, -5.5] | 56.5 | 91.1 | 98.8 | 68.4 | 402 | 2738 | 84 | 279 | 597 |
| block_same_cells | 59.7 | 61.1 ± 3.1 | -3.4 [-6.8, -0.4] | 63.7 | 91.5 | 99.5 | 87.6 | 402 | 2614 | 49 | 260 | 543 |

## 2. 직접 비교 (Step SR 차이, task paired bootstrap)

| A − B | Δ [95% CI] |
|---|---|
| interleave − generic_current | -3.5 [-7.1, -0.2] |
| interleave_crop − interleave | +2.2 [-0.7, +5.4] |
| interleave_only − block_same_cells | -4.4 [-7.7, -1.2] |
| interleave_crop_only − interleave_only | -1.9 [-4.8, +0.6] |
| interleave_crop_only − block_same_cells | -6.4 [-9.7, -3.1] |

## 3. 페이지 유형별 Step SR (step 평균)

| 유형 | step | generic_current | interleave | interleave_crop | interleave_only | interleave_crop_only | block_same_cells |
|---|---|---|---|---|---|---|---|
| body | 150 | 68.7 | 66.7 | 69.3 | 57.3 | 58.0 | 64.0 |
| form | 124 | 54.8 | 54.0 | 54.8 | 52.4 | 49.2 | 54.0 |
| table | 34 | 67.6 | 64.7 | 70.6 | 55.9 | 55.9 | 70.6 |
| image | 94 | 58.5 | 50.0 | 47.9 | 50.0 | 47.9 | 56.4 |
