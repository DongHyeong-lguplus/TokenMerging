# 작업 순서와 완료 기준

Claude Code에게는 "TASKS.md의 T<n>을 진행해"처럼 한 번에 하나씩 맡긴다.
각 작업은 **완료 기준을 전부 통과해야** 끝난 것으로 표시한다. 통과하지 못한 기준은 남겨 두고 이유를 적는다.

일정 목표: T0–T3 1주차, T4–T6 2주차, T7–T9 3주차, T10–T11 4주차 (ARR 마감 2027-01-04).

---

## T0. 환경 점검

- `docs/SETUP.md` 0~7단계를 끝내고 `/check-env`를 실행한다.
- 완료 기준
  - [ ] `/check-env` 표의 필수 항목이 모두 OK
  - [ ] `pip freeze > requirements.lock` 저장

## T1. 저장소 뼈대와 config 로더

- `CLAUDE.md`의 목표 구조대로 `src/wac/` 패키지를 만든다.
- `config.py`: 네 YAML을 읽어 pydantic 모델로 검증한다. `same_as`, `base`, `protocol.budget.*` 같은 참조를 풀어 최종 설정을 만든다.
- `logging/schema.py`: `protocol.yaml`의 로그 필드를 그대로 정의한다.
- 완료 기준
  - [ ] `python -m wac.config --validate`가 통과한다
  - [ ] `python -m wac.config --show --baseline <id> --benchmark <id>`가 참조가 풀린 최종 설정을 출력한다 (`/run-baseline`이 사용)
  - [ ] 존재하지 않는 id를 참조하는 테스트 config에서 에러가 난다 (`tests/test_config.py`)
  - [ ] `TODO` 값을 가진 필드를 실행 전에 경고한다

## T2. 모델 파일럿 (generic_current)

- vLLM 백엔드와 AgentLab 연동을 만든다. AgentLab에서 OpenAI 호환 서버를 쓰는 방법은 `src/agentlab/llm/` 소스를 읽고 정한다.
- `/run-baseline generic_current workarena_l1_pilot`를 8B와 32B로 실행한다.
- `models.yaml`의 `pilot_gate` 규칙으로 메인 모델을 정하고 사용자에게 보고한다.
- 완료 기준
  - [ ] 두 모델의 성공률, 평균 스텝, 평균 프롬프트 토큰이 로그에서 계산돼 있다
  - [ ] 1280x720 스크린샷 한 장의 실제 시각 토큰 수를 재서 `models.yaml`의 `tokens_per_screenshot`에 기록
  - [ ] 메인 모델 결정을 사용자가 확인

## T3. 관찰 저장과 리플레이 하네스

- 온라인 실행 중 스텝마다 `axtree_object`, `extra_element_properties`, 스크린샷, 액션을 저장한다.
- `runners/replay.py`: 저장된 관찰을 순서대로 넣고(teacher forcing) 각 방법의 액션을 기록된 액션과 비교한다.
- 완료 기준
  - [ ] T2 궤적을 같은 백엔드·temperature 0으로 리플레이하면 액션 일치율 ≥ 99%
  - [ ] 리플레이 1회가 환경 없이 GPU만으로 돈다

## T4. HF stateful 백엔드

- 세션별 캐시 객체, 명시적 `position_ids`, 토큰 구간 단위 eviction API(`keep_idx`), 구역별 토큰 계산(protected / memory / current / generated)을 구현한다.
- 지원 버전의 transformers 캐시 API를 소스에서 확인하고 쓴다.
- 완료 기준
  - [ ] eviction 없이 턴을 이어 쓴 결과와 매 스텝 전체 재-prefill 결과가 20개 기록 스텝에서 같은 greedy 액션
  - [ ] eviction 후 남은 토큰의 위치 번호가 원래 값과 같다 (단위 테스트)
  - [ ] 지연 측정이 `protocol.yaml latency` 규칙(sync, warmup)을 따른다

## T5. reference·context 베이스라인

- `full_context`, `last_k`, `obs_masking`, `resend_prefix_cache`.
- 완료 기준
  - [ ] 각 베이스라인이 `workarena_l1_pilot`과 리플레이에서 로그 스키마 검사를 통과
  - [ ] `resend_prefix_cache`의 액션이 `full_context`와 일치 (다르면 원인 보고)
  - [ ] `full_context`의 overflow 횟수가 로그에 기록된다

## T6. KV 베이스라인

- 먼저 kvpress가 Qwen3-VL 언어 모델 부분에 붙는지 확인한다. 안 되면 SnapKV 점수 계산만 가져와 T4 eviction API 위에 구현한다.
- `streamingllm_6k`, `snapkv_6k`. 예산 sweep은 `protocol.budget.sweep`.
- 완료 기준
  - [ ] 모든 스텝에서 기억 길이 ≤ 예산 (`assert_budget`), protected 접두는 한 토큰도 지워지지 않음
  - [ ] eviction이 스텝 경계에서만 일어남
  - [ ] 리플레이에서 예산별 액션 일치율 곡선이 나온다

## T7. input 베이스라인

- `axtree_only`, `screenshot_only`(SoM 켬), `fastv`, `focusagent`.
- FocusAgent 코드는 AgentLab 저장소에서 찾는다(CLAUDE.md 참고). 찾지 못하면 논문 부록의 프롬프트로 재구현하고 그 사실을 기록한다.
- 완료 기준
  - [ ] 각 방법의 현재 관찰 토큰 감소율이 로그에 있다
  - [ ] `focusagent`의 retriever 호출 시간이 `compression_ms`에 들어간다
  - [ ] `fastv` 적용 시 DeepStack 특징을 같은 인덱스로 처리했음을 테스트로 확인

## T8. combo 베이스라인

- `focus_snapkv`: focusagent로 줄인 관찰 위에 snapkv_6k.
- 완료 기준
  - [ ] T6·T7 완료 기준을 동시에 만족

## T9. 분석 스크립트

- `analysis/dom_change.py`: 연속 스텝 DOM 변화 비율 r = (변경 + 추가 + 삭제 element 토큰 수) / (새 페이지 토큰 수). 액션 유형(click, fill, select, scroll, goto)별 히스토그램. Mind2Web과 T2 궤적 둘 다.
- `analysis/aggregate.py`: 성공률 ± SE, full 대비 유지율, paired bootstrap 95% CI, 토큰·지연·메모리 표. `/report-results`가 이것을 호출한다.
- 완료 기준
  - [ ] 히스토그램 그림과 원자료 CSV가 `results/analysis/`에 저장
  - [ ] 집계표의 모든 숫자가 로그 파일 경로로 추적된다

## T10. WebChoreArena 연동

- 저장소의 BrowserGym 폴더를 읽고 연동 방식, max_steps, `type_main` 값, 평가에 필요한 키를 확인해 `benchmarks.yaml`의 TODO를 채운다(사용자 확인 후).
- image 전용 태스크 포함 여부를 사용자와 정한다.
- 완료 기준
  - [ ] `small_set_ids.txt` subset에서 `generic_current`가 끝까지 돈다
  - [ ] 사이트별 리셋 순서가 지켜진다

## T11. 본 실행 (사용자 확인 후)

- WorkArena L1 330 episode × 3회: priority 1–3 베이스라인
- WebChoreArena memory subset: reference + kv 그룹
- 완료 기준
  - [ ] `/report-results` 표 생성
  - [ ] 실패·중단 episode 목록과 재실행 기록

## T12. 입력 라우팅 구현 (제안 방법 입력 압축)

- `configs/input_routing.yaml` 규칙을 구현한다. 베이스라인은 이 파일을 쓰지 않는다.
- 관찰 수집: `benchmarks.yaml common.observation`의 `axtree_scope: full_page`, `axtree_sections`, `collect_computed_style`. 섹션 구분은 `extra_element_properties`의 bbox·visibility(IntersectionObserver 비율)로 한다.
- DOM: lossless 변환 → 섹션별 상세도 → 규칙 기반 relevance(LLM 호출 없음). 예산 초과 시 `budget_order` 순서로 줄이고, interactive element의 bid+role은 지우지 않는다.
- 스크린샷: vision encoder+merger 출력에서 패치를 제거(LLM 전), DeepStack 특징도 같은 인덱스로 제거, 남은 토큰은 원래 M-RoPE 위치 유지. `layout_grid.stride`(TODO)는 이 작업에서 정하고 사용자 확인 후 기록한다.
- 완료 기준
  - [ ] interactive element의 bid+role이 모든 스텝에서 남아 있음을 테스트로 확인
  - [ ] 패치 제거 후 DeepStack 특징 인덱스와 M-RoPE 위치가 원래 값과 일치 (단위 테스트)
  - [ ] relevance 단계에서 LLM 호출이 없고, 축소 비용이 `compression_ms`에 들어간다
  - [ ] 페이지 유형(본문/폼/표/이미지)별 중복 판정 패치 비율을 로그에서 집계
  - [ ] `encoder_ms`가 스텝 지연(`step_total_ms`)에서 차지하는 비율 보고 (크면 픽셀 단계 크롭을 확장 실험으로 제안)

- 진행 기록 (2026-12-02)
  - 스크린샷 쪽만 구현: `src/wac/input/overlap.py`(판정), `src/wac/backends/qwen3vl_prune.py`(임베딩/층 제거), `scripts/m2w_patchdrop.py`(MM-Mind2Web 오프라인 실행). DOM 쪽 lossless·섹션·relevance는 아직 없음
  - Mind2Web에는 computed style이 없어 시각 신호는 경량 방법(패치 색 분포)으로 판정. focused_element, last_action_target은 오프라인 데이터에 없어 미지원으로 로그
  - 텍스트 element 판정에 밀도 조건 추가(bbox 면적 ≤ 3 × 글자수 × 0.6·hl × hl, hl = min(높이, 48px)). 짧은 캡션을 가진 큰 배너·패널 div가 bbox 전체를 텍스트 영역으로 만드는 문제를 시각화로 확인하고 고침
  - 테스트: `tests/test_overlap.py`(CPU 9개), `tests/test_qwen3vl_prune.py`(GPU 3개: HF generate와 동일 출력, 임베딩 단계 제거 = HF forward on subset(DeepStack 같은 인덱스), 원래 M-RoPE 위치 유지)

  - 1차 결과(2026-12-02, `results/tables/mm_mind2web_dev_vpdom.md`): 엄격한 3조건 판정은 시각 토큰의 5.3%만 중복으로 표시. 전부 지워도 Step SR 차이 -1.2%p [-4.1, +1.3](불명확). 같은 개수 무작위·FastV·SSP-like와 구분되지 않음. 판정 CPU 비용(중앙값 30ms)이 prefill 절감(약 8ms)보다 큼
  - 고정 예산 실험(2026-12-03, `results/tables/mm_mind2web_dev_vpdom_budget.md`, `m2w_patchdrop.py --mode budget`): 전체 시각 토큰 880개 중 25/50/75%를 지움. ours(overlap → background(격자 유지) → other → … → 시각 전용 마지막), ours_linkaware(링크 안 텍스트 색은 시각 신호로 안 봄), SSP-like, FastV, random. 같은 예산에서 ours와 다른 방법의 Step SR 차이는 모든 예산에서 CI가 0을 포함. 75%에서 FastV만 기준 대비 유의한 하락(-4.7%p [-8.3, -1.5]). link-aware는 overlap을 5.3% → 6.4%로 늘렸을 뿐 정확도 차이 없음. 기준 출력은 비율 실험과 402/402 step 동일
  - 텍스트 쪽 중복 제거(2026-12-03, `results/tables/mm_mind2web_dev_vpdom_text.md`, `scripts/m2w_textdedup.py`, `src/wac/input/textdedup.py`): viewport DOM 구역에서 스크린샷에 온전히·읽을 수 있게 보이는 텍스트 줄을 지움(interactive·후보 줄은 보호, 후보 목록은 그대로). DOM 1082토큰 중 22.2%(240토큰)가 중복 판정. text_dedup +0.5%p [-1.2, +2.3], 같은 토큰 수 무작위 -0.0, 요소별로 한 채널만 남기는 complement +0.5. DOM 구역을 통째로 빼도(dom_none) -2.6 [-6.4, +1.3]이라, 이 벤치마크에서는 viewport DOM 텍스트도 결정적이지 않음(후보 목록이 정보를 대부분 가짐). 테스트 `tests/test_textdedup.py`(CPU 3개)
  - 층별 점진 제거(2026-12-03, `results/tables/mm_mind2web_dev_vpdom_prog.md`, 예시 `results/analysis/progressive/examples.md`, `scripts/m2w_progressive.py`, `Qwen3VLPruner.generate_progressive`): 쿼리 쪽(시스템·과제·이전 액션·후보 목록·질문, 보호 DOM 줄 머리)은 남기고 이미지+viewport DOM 토큰을 층 L 앞에서 누적 50→25→12.5%로 줄임. 일정 pdrop(L9/18/27), early(L2/9/18) × 점수 last·tail·random × pool joint·group. 12.5%까지 줄이면 무작위는 유의한 하락(pdrop -4.2, early -8.3), attention 점수는 pdrop에서 -1.9 [-5.3, +1.2]. joint에서 모델은 앞층에서 이미지를 먼저 버림(L2: 이미지 24%, DOM 92% 생존). 정답 element의 이미지 칸·DOM 줄 토큰은 평균의 2–3배 살아남고, 중복 판정 overlap 칸은 가장 먼저 버려짐. GPU 테스트 추가(전 단계 keep=1 == 기준, 1단계 이미지 전용 == 기존 FastV 경로)
  - 이미지 패치를 DOM 줄 사이에 넣기(2026-12-03, `results/tables/mm_mind2web_dev_vpdom_interleave.md`, `scripts/m2w_interleave.py`): 각 칸을 가장 작은 DOM 줄 element에 배정(평균 880칸 중 402칸, 40.7묶음)하고 그 줄 뒤에 작은 이미지 묶음으로 넣음(M-RoPE는 get_rope_index 이미지 규칙, 기준 조건 수동 구성 = processor 결과를 매 step assert). 같은 880칸을 옮기기만 해도 vision embedding 단계 삽입은 -3.5 [-7.1, -0.2], 입력 단계 crop은 -1.3 [-4.6, +1.9]. element 칸만 남길 때 DOM 사이에 넣으면 같은 칸을 앞쪽 블록으로 둔 것보다 -4.4 [-7.7, -1.2]. 이미지 페이지에서 손실이 가장 큼
  - DOM 내부 축소·FlashVID 이식(2026-12-03, `results/tables/mm_mind2web_dev_vpdom_inner.md`, `scripts/m2w_inner.py`, `src/wac/input/flashvid_ops.py`, `Qwen3VLPruner.generate_ops`/`vit_last_attention`): 보호 안 된 DOM 줄의 `[bid] <tag attrs>` 머리(196토큰)를 임베딩 단계에서 지우면 +1.8 [-0.1, +4.1], 텍스트에서 지우면 +0.3. LLM 2층 앞 DOM 토큰 25% 유지는 FastV -3.0, 무작위 -2.6, FlashVID식 병합 -1.0. 이미지 FlashVID(880→220)는 -2.5로 고정 예산 실험의 무작위·SSP-like와 구분 안 되고, ViT attention 재계산 70 ms 때문에 step 시간 이득이 없음. FlashVID 공개 코드는 비디오 전용·transformers 4.57용이라 알고리즘만 이식(TSTM은 이미지 1장에 해당 없음)
  - DOM 토큰 병합(2026-12-03, `results/tables/mm_mind2web_dev_vpdom_merge.md`, `scripts/m2w_merge.py`): 지우지 않고 그룹 평균으로 합침. DPC-kNN 군집(25%: L0 -2.5, L2 -1.4) / 줄 단위 연속 조각(25%: L0 -2.2, L2 -2.0; 50% L2 -1.3), markup 제거 + 줄 병합 -1.5. 모두 CI가 0을 포함하고 병합끼리 차이 없음. 같은 25% 예산에서 FastV·무작위보다 +0.6~+1.6(유의하지 않음), FlashVID와 비슷. markup만 지운 dom_markup_emb보다는 -3.2~-3.8로 유의하게 낮음 → 이 설정에서 DOM은 "섞어서 줄이기"보다 "구조 머리만 지우기"가 낫다
  - 공개 웹 에이전트 비교(2026-12-03, `results/tables/mm_mind2web_dev_vpdom_agents.md`, `scripts/m2w_agents.py`, `src/wac/input/web_agents.py`): MindAct(ranker top-20, LLM multi-choice), SeeAct(text_choice), FocusAgent(line retriever), LCoW(self-contextualization; 학습된 모듈 미공개)를 같은 Qwen3-VL-8B로 학습 없이 실행. Prune4Web은 공식 코드가 없어 재구현만 하고 돌리지 않음(`m2w_prune4web.py`). 결과(Step SR): 기준 61.9, mindact_rank20 63.9(+1.5, n.s.), mindact_mc 42.3, seeact_choice 37.6, focus_dom 61.2(−1.1, n.s., 파싱 성공 40.3%, 13 s/step), lcow_selfctx_dom 58.2(−5.0, 유의). dom_markup_emb − focus_dom +2.9 [+0.3, +5.6]

## T13. 패치 제거 ablation

- `baselines.yaml` group: ablation (`dedup_overlap`, `dedup_random`, `dedup_synergy_first`, `drop_stage_layer2`, `drop_stage_layer4`), sweep `drop_ratio` [0.25, 0.5, 0.75].
- `dedup_random`, `dedup_synergy_first`는 같은 스텝 `dedup_overlap`의 실제 제거 수에 맞춘다.
- `drop_stage_layer*`는 `dedup_overlap`과 같은 마스크를 LLM 2·4번째 층에서 적용한다. 층 번호 기준과 DeepStack 주입 층과의 순서를 소스로 확인해 기록한다.
- 먼저 `mm_mind2web` dev_subset 또는 `workarena_l1_pilot`에서 돌린다.
- 완료 기준
  - [ ] 세 선택 조건의 스텝별 제거 수가 일치함을 로그로 확인
  - [ ] 페이지 유형(본문/폼/표/이미지)별 중복 판정 패치 비율을 로그에서 집계
  - [ ] 임베딩 단계 vs 2·4층 제거 결과 비교표 (정확도, 토큰, 지연)
  - [ ] `encoder_ms`가 스텝 지연에서 차지하는 비율 보고 (크면 픽셀 단계 크롭을 확장 실험으로 제안)
