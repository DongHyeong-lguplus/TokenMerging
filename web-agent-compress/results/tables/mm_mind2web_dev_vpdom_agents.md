# mm_mind2web_dev_vpdom 공개 웹 에이전트 파이프라인 비교 (학습 없음, 같은 세팅)

- 모델 qwen3vl_8b, run0, HF 백엔드, temperature 0. 조건 7개 × 402 step. 모든 LLM 호출은 같은 Qwen3-VL-8B, 후보 50개·crop·viewport DOM 동일
- 출처: MindAct(OSU Mind2Web@33bd95c, ranker osunlp/MindAct_CandidateGeneration_deberta-v3-base@92d3ddcb), SeeAct(OSU SeeAct@2434627, offline text_choice), FocusAgent(AgentLab PR #302 @9873a71, line retriever 기본값), LCoW(dgjun32/lcow_iclr2025@9190caa, 학습된 contextualizer 미공개 → 저장소의 self-contextualization 프롬프트)
- MindAct ranker recall@20(정답이 후보에 있는 374 step): 99.7%
- FocusAgent: 답 파싱 성공 40.3% (실패 시 전체 DOM, 원 코드 동작), 남긴 DOM 줄 비율 평균 77.2%, 정답 DOM 줄 유지 95.2%
- LCoW: <extraction> 파싱 성공 100.0%, 정답 bid가 extraction에 남은 비율 62.4%
- mindact_mc·seeact_choice는 별도 grounding 호출 없이 방법 자체가 답을 낸다(프롬프트·후보 표현도 원 코드). 나머지는 축소된 관찰을 우리 grounding 프롬프트에 넣는다
- 로그 스키마 검사: 통과
- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 402/402 step 액션 동일
- 지연은 첫 3 step 제외 중앙값(모든 호출 합), CI는 task 단위 paired bootstrap 10000회

## 1. 결과표

| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | Op F1 | LLM 호출 수 | 마지막 호출 입력 토큰 | 모든 호출 입력 토큰 | 모든 호출 생성 토큰 | step ms |
|---|---|---|---|---|---|---|---|---|---|---|
| generic_current | 61.9 | 64.5 ± 3.1 | - | 66.2 | 91.9 | 1.0 | 3092 | 3092 | 12 | 593 |
| random_cand20 | 28.6 | 30.7 ± 3.1 | -33.8 [-42.3, -25.3] | 31.1 | 89.8 | 1.0 | 2536 | 2536 | 12 | 528 |
| mindact_rank20 | 63.9 | 66.1 ± 3.4 | +1.5 [-2.9, +5.9] | 68.4 | 92.2 | 1.0 | 2541 | 2541 | 12 | 739 |
| mindact_mc | 42.3 | 47.7 ± 3.4 | -16.9 [-23.6, -10.2] | 46.5 | 84.0 | 11.3 | 1917 | 22710 | 104 | 4259 |
| seeact_choice | 37.6 | 41.7 ± 3.3 | -22.9 [-29.7, -16.1] | 41.3 | 89.5 | 2.1 | 2364 | 4040 | 334 | 7214 |
| focus_dom | 61.2 | 63.4 ± 3.1 | -1.1 [-2.9, +0.5] | 65.7 | 92.4 | 2.0 | 2912 | 4575 | 667 | 13032 |
| lcow_selfctx_dom | 58.2 | 59.6 ± 3.0 | -5.0 [-9.7, -0.2] | 62.4 | 92.6 | 2.0 | 2283 | 3989 | 522 | 10029 |

## 2. 직접 비교 (Step SR 차이, task paired bootstrap)

| A − B | Δ [95% CI] |
|---|---|
| mindact_rank20 − random_cand20 | +35.3 [+26.3, +43.9] |
| focus_dom − lcow_selfctx_dom | +3.8 [-0.6, +8.3] |
| mindact_mc − seeact_choice | +6.0 [-1.2, +13.3] |

## 3. 우리 쪽 입력 축소 조건과 비교 (같은 402 step, 같은 기준 재현)

| 우리 조건 (result id) | Step SR | 프롬프트 토큰 | step ms | 우리 − focus_dom [95% CI] | 우리 − lcow_selfctx_dom [95% CI] |
|---|---|---|---|---|---|
| dom_markup_emb (mm_mind2web_dev_vpdom_inner) | 62.9 | 2896 | 580 | +2.9 [+0.3, +5.6] | +6.7 [+1.2, +12.6] |
| text_and_overlap (mm_mind2web_dev_vpdom_text) | 63.4 | 2805 | 593 | +1.9 [-0.9, +4.6] | +5.7 [+1.6, +10.0] |
| text_dedup (mm_mind2web_dev_vpdom_text) | 62.7 | 2852 | 602 | +1.6 [-0.7, +4.1] | +5.5 [+0.5, +10.4] |
| budget_ours@drop_ratio=0.5 (mm_mind2web_dev_vpdom_budget) | 60.4 | 2652 | 574 | -1.1 [-4.9, +2.5] | +2.7 [-1.4, +6.8] |
