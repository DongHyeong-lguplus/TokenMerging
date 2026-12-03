# 실험 명세 (MM-Mind2Web dev_subset, 학습 없음)

현재까지 돌린 입력 축소 실험의 공통 세팅, 실험별 조건, 실행·집계 스크립트, 결과 위치를 정리한다.
결과 숫자는 모두 `results/` 로그에서 집계한 표(`results/tables/*.md`)에서 옮겼다. 자세한 수치는 표를 본다.

## 1. 공통 세팅

| 항목 | 값 |
|---|---|
| 모델 | Qwen3-VL-8B-Instruct, rev `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, bf16, SDPA attention (`models.yaml`의 flash_attention_2와 다름) |
| 백엔드 | HF transformers 5.22.2 + 직접 짠 layer loop(`src/wac/backends/qwen3vl_prune.py`), DynamicCache, `position_ids`(M-RoPE) 명시 |
| 이미지 | `web-agent-compress-hf:0.1` (torch 2.14.0+cu130). Prune4Web만 `:0.2`(rapidfuzz 3.13.0, nltk 3.9.1 추가) |
| GPU | RTX 4090 24GB 1장 |
| 벤치마크 | Multimodal-Mind2Web `test_task`, `benchmarks.yaml` `dev_subset` (50 task, seed 0) → 402 step |
| 평가 방식 | teacher forcing 단일 step(이전 액션은 텍스트 `action_reprs`로만 주어짐, 과거 관찰·KV 없음), 객관식 |
| 후보 목록 | 정답 element + 무작위 negative, 총 50개(`n_candidates`), seed `0:{action_uid}`. 28/402 step은 정답이 후보에 없음 |
| 스크린샷 | 정답 bbox 중심으로 1280×720 crop → 22×40 격자 = 시각 토큰 880개(32×32 px/토큰) |
| 프롬프트 | system → 이미지 → Task → Previous actions → viewport DOM(`[bid] <tag attrs> text`, 150자 제한) → 후보 목록(KEEP_ATTRS, 120자) → 질문 |
| 출력 | `ELEMENT: <글자> / ACTION: CLICK|TYPE|SELECT / VALUE:`, temperature 0, `protocol.yaml` `max_new_tokens` |
| 지표 | Step SR(element + op 모두 맞음; step 평균·task 평균 둘 다), Ele.Acc, Op F1, 토큰 수, encoder/축소/prefill/step 지연 |
| 통계 | task 단위 paired bootstrap 10000회 95% CI, 지연은 첫 3 step 제외 중앙값 |
| 기준(reference) | `generic_current`: Step SR 61.9 (task 평균 64.5), 프롬프트 약 3092토큰(텍스트 약 2212 + 시각 880), prefill 323 ms, step 594 ms. 모든 run에서 기준 액션 402/402 재현 |
| 보호 규칙 | interactive tag/role, 링크 안 텍스트, 후보 bid는 지우지 않는다(`input_routing.yaml` never_drop). 후보 목록은 Prune4Web 외에는 건드리지 않는다 |

실행: `OWNER=yohan NAME=<이름> [DETACH=1] scripts/hf-docker.sh scripts/<runner>.py` (저장소 → `/work`, 실험 데이터 → `/data`).
로그: `results/<result_id>/<condition>/qwen3vl_8b/run0/{steps.jsonl,run_config.json}` (`protocol.yaml` 스키마).

## 2. 실험 목록

| result id | 질문 | runner / 집계 | 결과표 |
|---|---|---|---|
| `mm_mind2web_dev` | 채널 ablation 파일럿(vLLM) | `m2w_pilot.py` / `m2w_aggregate.py` | `results/tables/mm_mind2web_dev.md` |
| `mm_mind2web_dev_vpdom` (T13) | DOM과 겹치는 패치를 비율만큼 지우면? | `m2w_patchdrop.py --mode ratio` / `patchdrop_aggregate.py` | `..._vpdom.md` |
| `..._vpdom_budget` | 시각 토큰 25/50/75% 고정 예산에서 우리 규칙 vs FastV·SSP·random | `m2w_patchdrop.py --mode budget` / `patchdrop_budget_aggregate.py` | `..._budget.md` |
| `..._vpdom_text` | 이미지와 중복인 DOM 텍스트 줄 제거, 상보 제거(complement) | `m2w_textdedup.py` / `textdedup_aggregate.py` | `..._text.md` |
| `..._vpdom_prog` | FastV/PDrop식 층별 점진 제거(DOM+이미지, query 보존) | `m2w_progressive.py` / `progressive_analysis.py` | `..._prog.md`, `results/analysis/progressive/` |
| `..._vpdom_interleave` | 이미지 패치를 DOM 줄 사이에 끼워 넣기(임베딩 단 vs 입력 crop) | `m2w_interleave.py` / `interleave_aggregate.py` | `..._interleave.md` |
| `..._vpdom_inner` | DOM 내부 토큰 제거(markup, FastV, FlashVID), 이미지 FlashVID | `m2w_inner.py` / `inner_aggregate.py` | `..._inner.md` |
| `..._vpdom_merge` | DOM 토큰 병합(DPC-kNN 군집 vs 줄 단위) | `m2w_merge.py` / `merge_aggregate.py` | `..._merge.md` |
| `..._vpdom_p4w` | Prune4Web(학습 없는 zero-shot 재현) — **구현만, 미실행** | `m2w_prune4web.py` / `p4w_aggregate.py` | - |
| `..._vpdom_agents` | 공개 웹 에이전트(MindAct, SeeAct, FocusAgent, LCoW) 같은 세팅 비교 | `m2w_agents.py` / `agents_aggregate.py` | `..._agents.md` |

## 3. 실험별 조건과 주요 결과 (Step SR step 평균, Δ = task 평균 차이 [95% CI])

### 3.1 고정 예산 시각 토큰 제거 (`_budget`)
- 조건: `budget_{ours,ours_linkaware,ssp_like,fastv,random}` × 제거 비율 {0.25, 0.5, 0.75} (시각 880개 대비), `dedup_overlap_linkaware@1.0`.
- ours 제거 순서(`overlap.py::select_budget`): DOM과 겹침(coverage 순) → 배경(격자 유지) → 기타 → DOM에 없는 텍스트 → 대표 → 시각 신호 → 불일치 → 항상 유지.
- 결과: 25%에서 ours 60.9 / ssp 62.2 / fastv 60.7 / random 61.9, 75%에서 ours 58.0 / ssp 60.0 / fastv 57.5(유의하게 하락) / random 59.5. 방법 간 차이는 유의하지 않음.

### 3.2 DOM 텍스트 중복 제거 (`_text`)
- 판정: 텍스트 element, 내용이 DOM에 있고, 보호 대상이 아니며, crop 안에 완전히 들어가고, 높이 ≥ min_text_px → 중복 줄. 평균 DOM 1082토큰 중 240토큰(22%).
- 조건: text_dedup, text_random(토큰 수 맞춘 대조), complement(줄 또는 셀 중 싼 쪽 제거), complement_random, text_and_overlap, dom_none.
- 결과: text_dedup 62.7 (+0.5), complement 63.2 (+0.5), text_and_overlap 63.4 (+0.8), dom_none 59.7 (−2.6). 모두 CI가 0을 포함.

### 3.3 층별 점진 제거 (`_prog`)
- 일정: pdrop = 층 9/18/27에서 누적 유지 0.5/0.25/0.125, early = 층 2/9/18. 점수: 마지막 토큰(last) 또는 질문 꼬리(tail) attention, joint/group pool, random 대조.
- 결과: pdrop last/tail_group 59.7 (−1.9, 유의하지 않음), random −4.2, early −4.8 ~ −8.3. joint pool에서는 2층에서 이미지가 먼저 빠짐(이미지 24% vs DOM 92% 생존). 정답 셀·정답 DOM 줄은 2~3배 더 오래 살아남는다.

### 3.4 이미지 패치 interleave (`_interleave`)
- 셀을 bbox 중심이 들어가는 가장 작은 DOM 줄에 배정해 그 줄 뒤에 넣는다. 임베딩 단(전체 ViT 특징 재배치)과 입력 crop(줄마다 crop을 따로 인코딩) 두 가지.
- 결과: interleave −3.5 (유의), interleave_crop −1.3, interleave_only −7.9 vs block_same_cells −3.4 (배치만으로 −4.4, 유의). crop은 encoder가 약 35 ms 더 든다.

### 3.5 DOM 내부 제거와 FlashVID (`_inner`)
- 제거 대상: 보호 줄의 `[bid] <tag>` 머리를 뺀 DOM 토큰. FlashVID(github.com/Fanziyang-v/FlashVID@983cce6) 이식: ADTS 70% + DPC-kNN 병합, 이미지 1장이라 TSTM 없음.
- 결과: dom_markup_emb 62.9 (+1.8 [−0.1, +4.1], 196토큰 감소, step 580 ms), dom_fastv_L2_k50 −4.5 (유의), dom_random_L2_k25 −2.6, dom_flashvid_L2_k25 61.4 (−1.0), img_flashvid_v25 −2.5, both_flashvid −5.7 (유의).

### 3.6 DOM 토큰 병합 (`_merge`)
- 대상: 3.5와 같은 DOM 제거 대상. 병합된 토큰 = 그룹 평균, 한 멤버의 원래 위치(position id)에 둔다.
- dpc: 대상 전체를 DPC-kNN 군집화(k = 남길 개수), 평균을 군집 중심 토큰에. line: DOM 줄마다 연속 조각 round(k·n)개로 나눠 평균을 조각의 마지막 토큰에.
- 단계: L0 = 입력 임베딩, L2 = 2층 직전 hidden state. 비율 k ∈ {25%, 50%}. markup_line_L2_k25 = markup 제거 후 줄 단위 병합.
- 결과: dpc L0/L2 25% 59.7/60.2 (−2.5/−1.4), dpc L2 50% 60.2 (−2.0), line L0/L2 25% 60.0/60.4 (−2.2/−2.0), line L2 50% 60.4 (−1.3), markup_line_L2_k25 60.4 (−1.5). 모두 CI가 0을 포함. 같은 25%에서 FastV·무작위 삭제보다 약간 높고(유의하지 않음) FlashVID와 비슷, dom_markup_emb(62.9)보다는 유의하게 낮음(−3.2 ~ −3.8). 프롬프트 3092 → 2682~2824토큰, step 561~624 ms

### 3.7 Prune4Web 재현 (`_p4w`) — 구현·단위 테스트만, 실행하지 않음
- 논문: Zhang et al., "Prune4Web: DOM Tree Pruning Programming for Web Agent", AAAI 2026 (arXiv 2511.21398). 공식 코드 미공개 → arXiv TeX 원본의 Algorithm 1과 부록 zero-shot 프롬프트(Table 10 planner, Table 12 filter)로 재구현(`src/wac/input/prune4web.py`).
- 흐름(같은 Qwen3-VL-8B가 세 역할, 학습 없음): planner(스크린샷+task+이전 액션 → JSON 하위 작업) → filter(planner 출력 → `keyword_weights`) → 고정 점수 함수 → top-N(논문 기본 20).
- 점수: `W[k] × α(매치) × β(속성)`, 매치 exact > phrase > word > fuzzy(rapidfuzz), 소문자 + Porter stemming. 논문에 상수가 없어 **α = 1.0/0.8/0.6/0.4, β = 1.0/0.7/0.3, θ = 0.8을 우리가 정했다**. 논문의 추가 보너스(최고 가중치 키워드·text_content 매치)는 값이 없어 뺐다.
- 조건: generic_current, p4w_cand20(후보 50 → 20), p4w_cand20_dom20(+viewport DOM도 점수 상위 20줄), p4w_full(+planner 하위 작업을 grounding 프롬프트에 넣음, 논문 grounder 입력에 가장 가까움), random_cand20(무작위 20개 대조).
- planner·filter 생성 시간은 축소 비용(`compression_ms`)으로 step 지연에 넣는다. step별 planner/filter 출력, 키워드, 후보 점수, 정답 recall@20은 `results/mm_mind2web_dev_vpdom_p4w/p4w_aux.jsonl`.
- 상태: 공식 코드가 없어 사용자 요청으로 공식 코드가 있는 방법(3.8)으로 대체. 필요하면 `IMAGE=web-agent-compress-hf:0.2 ... scripts/m2w_prune4web.py`로 바로 돌릴 수 있다

### 3.8 공개 웹 에이전트 파이프라인 비교 (`_agents`)
- 모든 LLM 호출은 같은 Qwen3-VL-8B, temperature 0, 같은 후보 50개·crop·viewport DOM. 학습 없음. 이미지 `:0.2`.
- 각 방법의 프롬프트는 저장소에서 그대로 가져왔다(`src/wac/input/web_agents.py`, Mind2Web `dom_utils.py`와 3-shot 프롬프트는 `src/wac/vendor/`에 MIT 라이선스와 함께 복사).

| 조건 | 출처 (커밋) | 무엇을 하나 | 우리 세팅에 맞춘 부분 |
|---|---|---|---|
| random_cand20 | - | 후보 50개 중 무작위 20개 | 대조군 |
| mindact_rank20 | OSU-NLP-Group/Mind2Web @33bd95c, ranker `osunlp/MindAct_CandidateGeneration_deberta-v3-base` @92d3ddcb | 원 코드의 후보 표현(`format_candidate`)과 질의(`task is: … Previous actions: …`)로 DeBERTa cross-encoder 점수 → 상위 20개만 grounding | 원래는 페이지 전체 후보에서 top-50을 뽑지만, 여기서는 같은 50개 안에서 20개로 줄임. HF 토크나이저가 protobuf 충돌로 안 떠서 sentencepiece로 같은 id를 만듦 |
| mindact_mc | 같은 저장소 `action_prediction` | 3-shot 프롬프트(`llm_prompt.json`), 정제 HTML 문맥(`format_input_multichoice`), 5개 + "None of the above"씩 토너먼트(`evaluate_dataset_llm`), max_new_tokens 50 | 스크린샷 없음(원래 텍스트 전용). 후보는 같은 50개 |
| seeact_choice | OSU-NLP-Group/SeeAct @2434627 | 1턴: 스크린샷 보고 다음 행동 서술, 2턴: y 위치 순 16/16/17 묶음 다지선다(+None) | 원래는 묶음마다 스크린샷을 그 묶음 주변으로 crop하지만 같은 1280×720 crop을 씀. 첫 번째 None이 아닌 묶음의 답을 채택 |
| focus_dom | ServiceNow/AgentLab PR #302 (imenelydiaker/AgentLab @9873a71) | line retriever 기본 설정(스크린샷·기록·예시 없음)으로 번호 붙인 viewport DOM에서 줄 범위 선택 → 나머지는 `... pruned N lines ...` | AXTree 대신 viewport DOM 줄. 파싱 실패 시 원 코드처럼 전체 유지. 생성 상한 1024 |
| lcow_selfctx_dom | dgjun32/lcow_iclr2025 @9190caa | `format_rephrase_prompt`로 reasoning + extraction 생성 → extraction이 DOM을 대체 | 학습된 contextualizer(Phi-3 SFT) 체크포인트가 공개되지 않아 같은 LLM이 스스로 contextualize(저장소의 selfctx 경로). 생성 상한 1024 |

- 결과 (`results/tables/mm_mind2web_dev_vpdom_agents.md`, 402 step, 기준 402/402 재현, Step SR은 step 평균, Δ는 task paired bootstrap 95% CI):

| 조건 | Step SR | Δ vs ref | LLM 호출 | 모든 호출 입력 토큰 | step ms |
|---|---|---|---|---|---|
| generic_current (기준) | 61.9 | - | 1.0 | 3092 | 593 |
| random_cand20 | 28.6 | −33.8 [−42.3, −25.3] | 1.0 | 2536 | 528 |
| mindact_rank20 | 63.9 | +1.5 [−2.9, +5.9] | 1.0 | 2541 | 739 |
| mindact_mc | 42.3 | −16.9 [−23.6, −10.2] | 11.3 | 22710 | 4259 |
| seeact_choice | 37.6 | −22.9 [−29.7, −16.1] | 2.1 | 4040 | 7214 |
| focus_dom | 61.2 | −1.1 [−2.9, +0.5] | 2.0 | 4575 | 13032 |
| lcow_selfctx_dom | 58.2 | −5.0 [−9.7, −0.2] | 2.0 | 3989 | 10029 |

- 요약: MindAct ranker(recall@20 99.7%)로 후보를 20개로 줄이면 기준과 차이가 없다(+1.5, 유의하지 않음). 방법 자체가 답을 내는 mindact_mc와 seeact_choice는 크게 떨어진다. FocusAgent는 답 파싱 성공이 40.3%뿐이어서 대부분 전체 DOM으로 돌아가고, 기준과 비슷하지만 step이 13 s다. LCoW self-contextualization은 유의하게 떨어진다(정답 bid가 extraction에 남는 비율 62.4%). 우리 dom_markup_emb는 focus_dom보다 +2.9 [+0.3, +5.6], lcow보다 +6.7 [+1.2, +12.6] 높고, 호출은 1회, 580 ms다.

## 4. 알려진 한계
- 학습 없음. 일부 임계값(중복 판정 등)은 같은 dev_subset에서 정했으므로 test_website 등 다른 split에서 다시 확인해야 한다.
- 단일 step teacher forcing이라 시간 축(델타 prefill, 기억 예산)은 아직 평가하지 않았다.
- 후보 목록에 정답이 없는 step 28개가 그대로 포함돼 있다(상한 93.0%).
- 새 데이터셋(WebLINX, VisualWebBench 등, `docs/DATASETS.md`)은 받아 두었지만 `benchmarks.yaml` 등록은 승인 대기.
