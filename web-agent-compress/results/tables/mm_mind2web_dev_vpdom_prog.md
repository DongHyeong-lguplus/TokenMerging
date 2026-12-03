# mm_mind2web_dev_vpdom 층별 점진 제거 (이미지 + viewport DOM, 쿼리 쪽 보존)

- 모델 qwen3vl_8b, run0, HF 백엔드, temperature 0. 조건 11개 × 402 step
- 쿼리 쪽(항상 남김): 시스템, 과제, 이전 액션, 후보 목록, 질문·템플릿, 보호 DOM 줄의 `[bid] <tag attrs>` 머리. 제거 대상: 이미지 토큰(group 0), viewport DOM 토큰(group 1)
- 일정(층 L 직전에 남기는 제거 대상 비율, 누적): `pdrop` L9:0.5, L18:0.25, L27:0.125; `early` L2:0.5, L9:0.25, L18:0.125
- 점수: last = 층 L-1에서 마지막 프롬프트 토큰의 attention(FastV), tail = 질문 꼬리("What is the next action?" + 템플릿) 토큰들의 평균 attention, random = 무작위. pool: joint = 이미지·DOM을 한 순위로(모델이 모달리티를 고름), group = 모달리티별 같은 비율
- 과제 문장은 DOM보다 앞에 있어 causal attention으로 DOM을 볼 수 없으므로 점수의 query로 쓰지 않음
- 로그 스키마 검사: 통과
- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 402/402 step 액션 동일
- 토큰 구성(step 평균): 전체 3092, 쿼리 쪽 1666, 이미지 880, DOM(제거 대상) 546
- 지연은 첫 3 step 제외 중앙값. CI는 task 단위 paired bootstrap 10000회

## 1. 정확도·지연

| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | 마지막 단계 남은 이미지 | 남은 DOM | prefill ms | step ms |
|---|---|---|---|---|---|---|---|---|---|
| generic_current | 61.9 | 64.5 ± 3.1 | - | 66.2 | 100.0 | 880 | 546 | 323 | 594 |
| prog_early_last_group | 55.7 | 58.7 ± 3.2 | -5.9 [-10.5, -1.2] | 59.7 | 70.6 | 110 | 68 | 211 | 476 |
| prog_early_last_joint | 56.5 | 59.6 ± 3.5 | -4.9 [-9.2, -0.9] | 61.2 | 71.9 | 76 | 103 | 210 | 477 |
| prog_early_random_group | 53.5 | 56.2 ± 2.9 | -8.3 [-12.7, -3.8] | 57.0 | 68.9 | 110 | 68 | 209 | 478 |
| prog_early_tail_group | 56.7 | 59.8 ± 2.8 | -4.8 [-9.3, -0.1] | 60.9 | 74.4 | 110 | 68 | 210 | 479 |
| prog_early_tail_joint | 57.7 | 60.8 ± 3.2 | -3.7 [-8.1, +0.5] | 61.9 | 74.1 | 64 | 114 | 210 | 477 |
| prog_pdrop_last_group | 59.7 | 62.7 ± 3.0 | -1.9 [-5.3, +1.2] | 63.7 | 83.8 | 110 | 68 | 238 | 511 |
| prog_pdrop_last_joint | 59.0 | 62.0 ± 3.1 | -2.6 [-5.8, +0.4] | 63.2 | 82.6 | 97 | 81 | 237 | 511 |
| prog_pdrop_random_group | 58.7 | 60.3 ± 3.0 | -4.2 [-8.4, -0.4] | 62.7 | 79.9 | 110 | 68 | 237 | 510 |
| prog_pdrop_tail_group | 59.7 | 62.6 ± 3.2 | -1.9 [-5.3, +1.2] | 64.2 | 84.8 | 110 | 68 | 238 | 511 |
| prog_pdrop_tail_joint | 58.5 | 60.8 ± 3.2 | -3.8 [-7.2, -0.7] | 62.9 | 86.1 | 109 | 69 | 237 | 511 |

같은 일정 안에서 점수 방식 비교 (Step SR 차이, task paired bootstrap)

| A − B | Δ [95% CI] |
|---|---|
| prog_pdrop_tail_group − prog_pdrop_random_group | +2.3 [-1.4, +6.6] |
| prog_pdrop_last_group − prog_pdrop_random_group | +2.4 [-0.6, +5.6] |
| prog_pdrop_tail_joint − prog_pdrop_tail_group | -1.9 [-5.2, +0.7] |
| prog_pdrop_last_joint − prog_pdrop_last_group | -0.7 [-2.1, +0.7] |
| prog_pdrop_tail_group − prog_pdrop_last_group | -0.0 [-2.0, +2.0] |
| prog_early_tail_group − prog_early_random_group | +3.6 [-1.2, +8.3] |
| prog_early_last_group − prog_early_random_group | +2.4 [-1.8, +6.7] |
| prog_early_tail_joint − prog_early_tail_group | +1.0 [-3.3, +5.4] |
| prog_early_last_joint − prog_early_last_group | +1.0 [-2.7, +4.6] |
| prog_early_tail_group − prog_early_last_group | +1.1 [-2.5, +4.7] |

## 2. 층별 생존율 — 일정 `pdrop` (각 단계 직후 남은 비율 %)

### 2a. 모달리티 (joint는 모델이 고른 결과, group은 비율 고정이라 같음)

| 조건 | L9 이미지 | L9 DOM | L18 이미지 | L18 DOM | L27 이미지 | L27 DOM |
|---|---|---|---|---|---|---|
| prog_pdrop_last_joint | 41.8 | 63.3 | 23.1 | 28.1 | 11.0 | 14.9 |
| prog_pdrop_last_group | 50.0 | 50.0 | 25.0 | 25.0 | 12.5 | 12.5 |
| prog_pdrop_tail_joint | 41.3 | 64.0 | 22.0 | 29.8 | 12.4 | 12.7 |
| prog_pdrop_tail_group | 50.0 | 50.0 | 25.0 | 25.0 | 12.5 | 12.5 |
| prog_pdrop_random_group | 50.0 | 50.0 | 25.0 | 25.0 | 12.5 | 12.5 |

### 2b. 이미지 칸: 중복 판정 범주·정답 element 칸별

| 조건 | 단계 | gold_cells | always_keep | visual_mismatch | visual_signal | representative | overlap | text_not_in_dom | background | other |
|---|---|---|---|---|---|---|---|---|---|---|
| prog_pdrop_last_joint | L9 (0.5) | 55.8 | 38.0 | 40.2 | 47.1 | 56.9 | 34.8 | 34.0 | 40.7 | 44.0 |
| prog_pdrop_last_joint | L18 (0.25) | 35.4 | 21.4 | 22.4 | 24.1 | 36.8 | 17.2 | 14.8 | 25.4 | 21.7 |
| prog_pdrop_last_joint | L27 (0.125) | 18.7 | 10.3 | 10.1 | 9.6 | 20.7 | 7.8 | 6.1 | 13.8 | 9.9 |
| prog_pdrop_last_group | L9 (0.5) | 64.1 | 48.2 | 49.4 | 53.8 | 65.5 | 46.1 | 43.3 | 47.3 | 52.6 |
| prog_pdrop_last_group | L18 (0.25) | 38.4 | 23.0 | 24.0 | 25.5 | 38.0 | 18.7 | 18.1 | 27.9 | 23.8 |
| prog_pdrop_last_group | L27 (0.125) | 21.7 | 11.2 | 10.9 | 11.1 | 21.9 | 8.3 | 8.0 | 16.0 | 11.6 |
| prog_pdrop_tail_joint | L9 (0.5) | 57.0 | 36.2 | 42.2 | 44.9 | 55.7 | 38.7 | 32.3 | 39.6 | 46.0 |
| prog_pdrop_tail_joint | L18 (0.25) | 34.4 | 19.2 | 23.1 | 20.4 | 30.4 | 19.7 | 15.6 | 24.7 | 22.8 |
| prog_pdrop_tail_joint | L27 (0.125) | 28.0 | 11.1 | 12.1 | 10.5 | 18.3 | 11.3 | 8.2 | 14.9 | 12.4 |
| prog_pdrop_tail_group | L9 (0.5) | 65.2 | 46.9 | 50.9 | 52.0 | 64.4 | 48.9 | 42.3 | 47.1 | 55.2 |
| prog_pdrop_tail_group | L18 (0.25) | 39.0 | 22.2 | 25.6 | 22.5 | 32.0 | 21.8 | 20.1 | 28.5 | 26.0 |
| prog_pdrop_tail_group | L27 (0.125) | 30.4 | 11.1 | 11.9 | 10.4 | 16.5 | 10.2 | 9.3 | 15.6 | 12.5 |

### 2c. DOM 토큰: 줄 종류별 (gold=정답 element 줄, task_word=과제·이전 액션 단어 포함, redundant=스크린샷과 중복 판정, protected=interactive·후보 줄의 텍스트)

| 조건 | 단계 | gold | task_word | no_task_word | redundant | protected | other_text |
|---|---|---|---|---|---|---|---|
| prog_pdrop_last_joint | L9 (0.5) | 53.5 | 63.5 | 63.1 | 68.8 | 54.3 | 76.2 |
| prog_pdrop_last_joint | L18 (0.25) | 35.8 | 29.5 | 27.0 | 30.5 | 24.0 | 34.2 |
| prog_pdrop_last_joint | L27 (0.125) | 28.0 | 16.0 | 14.1 | 17.0 | 11.1 | 21.0 |
| prog_pdrop_last_group | L9 (0.5) | 38.9 | 49.7 | 50.2 | 56.8 | 40.2 | 61.3 |
| prog_pdrop_last_group | L18 (0.25) | 27.9 | 26.1 | 24.2 | 28.1 | 20.1 | 31.5 |
| prog_pdrop_last_group | L27 (0.125) | 20.8 | 13.2 | 12.0 | 14.8 | 8.7 | 17.8 |
| prog_pdrop_tail_joint | L9 (0.5) | 57.6 | 65.4 | 63.0 | 64.8 | 59.9 | 75.9 |
| prog_pdrop_tail_joint | L18 (0.25) | 42.8 | 33.0 | 27.5 | 29.5 | 28.5 | 35.5 |
| prog_pdrop_tail_joint | L27 (0.125) | 38.3 | 14.8 | 11.1 | 11.1 | 13.9 | 13.6 |
| prog_pdrop_tail_group | L9 (0.5) | 43.8 | 51.0 | 49.3 | 52.1 | 45.4 | 59.1 |
| prog_pdrop_tail_group | L18 (0.25) | 32.9 | 27.3 | 23.3 | 25.6 | 22.9 | 30.5 |
| prog_pdrop_tail_group | L27 (0.125) | 30.3 | 14.2 | 11.3 | 11.6 | 12.9 | 14.3 |

## 2. 층별 생존율 — 일정 `early` (각 단계 직후 남은 비율 %)

### 2a. 모달리티 (joint는 모델이 고른 결과, group은 비율 고정이라 같음)

| 조건 | L2 이미지 | L2 DOM | L9 이미지 | L9 DOM | L18 이미지 | L18 DOM |
|---|---|---|---|---|---|---|
| prog_early_last_joint | 23.5 | 92.7 | 13.5 | 43.6 | 8.6 | 18.8 |
| prog_early_last_group | 50.0 | 50.0 | 25.0 | 25.0 | 12.5 | 12.5 |
| prog_early_tail_joint | 23.9 | 92.0 | 12.7 | 44.9 | 7.3 | 20.9 |
| prog_early_tail_group | 50.0 | 50.0 | 25.0 | 25.0 | 12.5 | 12.5 |
| prog_early_random_group | 50.0 | 50.0 | 25.0 | 25.0 | 12.5 | 12.5 |

### 2b. 이미지 칸: 중복 판정 범주·정답 element 칸별

| 조건 | 단계 | gold_cells | always_keep | visual_mismatch | visual_signal | representative | overlap | text_not_in_dom | background | other |
|---|---|---|---|---|---|---|---|---|---|---|
| prog_early_last_joint | L2 (0.5) | 32.9 | 22.5 | 19.6 | 23.9 | 22.7 | 19.7 | 21.8 | 25.1 | 25.4 |
| prog_early_last_joint | L9 (0.25) | 18.2 | 12.4 | 10.8 | 14.1 | 17.4 | 8.7 | 9.6 | 15.7 | 13.5 |
| prog_early_last_joint | L18 (0.125) | 11.9 | 8.3 | 6.7 | 8.0 | 12.9 | 5.1 | 4.7 | 10.9 | 7.9 |
| prog_early_last_group | L2 (0.5) | 61.8 | 49.7 | 49.5 | 51.4 | 60.9 | 50.8 | 46.0 | 45.7 | 54.9 |
| prog_early_last_group | L9 (0.25) | 32.8 | 24.0 | 23.4 | 27.2 | 38.4 | 20.1 | 17.8 | 24.6 | 25.8 |
| prog_early_last_group | L18 (0.125) | 18.9 | 11.6 | 11.4 | 12.3 | 20.9 | 8.2 | 6.9 | 14.9 | 11.3 |
| prog_early_tail_joint | L2 (0.5) | 30.9 | 22.4 | 19.8 | 26.0 | 23.4 | 20.7 | 22.3 | 24.1 | 26.7 |
| prog_early_tail_joint | L9 (0.25) | 18.1 | 11.2 | 10.9 | 14.6 | 17.1 | 10.6 | 8.5 | 12.4 | 14.2 |
| prog_early_tail_joint | L18 (0.125) | 11.3 | 6.6 | 6.2 | 7.2 | 10.2 | 6.0 | 4.3 | 8.3 | 7.5 |
| prog_early_tail_group | L2 (0.5) | 57.6 | 48.3 | 49.5 | 52.2 | 58.4 | 51.2 | 47.4 | 46.0 | 55.2 |
| prog_early_tail_group | L9 (0.25) | 33.9 | 23.5 | 25.1 | 27.2 | 37.6 | 23.0 | 18.5 | 22.7 | 27.8 |
| prog_early_tail_group | L18 (0.125) | 19.5 | 11.2 | 12.4 | 11.3 | 18.2 | 10.5 | 8.7 | 14.4 | 12.7 |

### 2c. DOM 토큰: 줄 종류별 (gold=정답 element 줄, task_word=과제·이전 액션 단어 포함, redundant=스크린샷과 중복 판정, protected=interactive·후보 줄의 텍스트)

| 조건 | 단계 | gold | task_word | no_task_word | redundant | protected | other_text |
|---|---|---|---|---|---|---|---|
| prog_early_last_joint | L2 (0.5) | 90.7 | 94.4 | 91.5 | 91.0 | 93.8 | 94.7 |
| prog_early_last_joint | L9 (0.25) | 34.1 | 44.4 | 43.0 | 48.9 | 35.2 | 54.6 |
| prog_early_last_joint | L18 (0.125) | 21.8 | 20.0 | 17.9 | 21.6 | 14.5 | 24.4 |
| prog_early_last_group | L2 (0.5) | 45.9 | 49.8 | 50.1 | 50.5 | 49.4 | 50.5 |
| prog_early_last_group | L9 (0.25) | 19.2 | 25.1 | 24.9 | 28.1 | 20.5 | 30.5 |
| prog_early_last_group | L18 (0.125) | 14.1 | 13.2 | 12.0 | 14.0 | 10.1 | 15.5 |
| prog_early_tail_joint | L2 (0.5) | 89.8 | 93.8 | 90.7 | 88.8 | 94.6 | 94.3 |
| prog_early_tail_joint | L9 (0.25) | 42.5 | 47.1 | 43.3 | 44.5 | 42.9 | 53.5 |
| prog_early_tail_joint | L18 (0.125) | 31.3 | 23.6 | 19.0 | 20.9 | 19.8 | 24.7 |
| prog_early_tail_group | L2 (0.5) | 49.4 | 51.0 | 49.3 | 46.1 | 54.4 | 48.1 |
| prog_early_tail_group | L9 (0.25) | 23.0 | 26.0 | 24.3 | 24.9 | 24.1 | 29.0 |
| prog_early_tail_group | L18 (0.125) | 17.7 | 13.9 | 11.5 | 12.5 | 11.9 | 14.5 |
