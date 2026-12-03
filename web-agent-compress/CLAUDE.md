# web-agent-compress

웹 에이전트 토큰 압축 연구(ACL 2027 목표, ARR 마감 2027-01-04 AoE)의 실험 저장소다.
**지금 단계의 범위는 베이스라인과 벤치마크 세팅뿐이다.** 제안 방법(ours)은 아직 구현하지 않는다.

## 연구 맥락

- 제안 방법은 DOM element 단위로 세 가지를 한다.
  1. 현재 관찰의 AXTree·스크린샷을 element별 모달리티 라우팅으로 줄인다.
  2. 같은 페이지의 작은 변화는 델타만 prefill하고, 페이지 전환 같은 큰 변화는 키프레임으로 새로 쌓는다.
  3. 과거 기억은 6144토큰 고정 예산으로 두고, "지금 화면에 없는 것만 기억"한다.
- 이 저장소의 베이스라인은 위 방법과 **같은 조건에서** 비교하려고 존재한다. 아래 공정 비교 규칙을 깨는 구현은 버그로 취급한다.

## 진실의 원천

- `configs/benchmarks.yaml`, `configs/baselines.yaml`, `configs/models.yaml`, `configs/protocol.yaml`
- 숫자(예산, max_steps, seed, viewport, 토큰 한도)는 코드에 하드코딩하지 않는다. 항상 config에서 읽는다.
- 작업 순서와 완료 기준은 `docs/TASKS.md`, 환경 설치는 `docs/SETUP.md`.
- config를 바꿔야 하면 먼저 사용자에게 묻는다. 바꾼 뒤에는 config 주석과 `docs/CHANGELOG.md`에 이유를 남긴다.

## 목표 저장소 구조

```
src/wac/
  config.py            # YAML 로드·검증 (pydantic). 존재하지 않는 id를 참조하면 즉시 에러
  backends/
    vllm_client.py     # OpenAI 호환 vLLM 서버 호출 (텍스트 수준 베이스라인)
    hf_stateful.py     # 세션별 KV 캐시를 소유하는 HF 백엔드 (KV 베이스라인, 이후 ours)
  agents/              # AgentLab AgentArgs 구현 (generic, focus 등)
  history/             # 과거 관찰 정책: full, last_k, obs_masking
  kv/                  # KV 정책: streamingllm, snapkv (+ 선택: rkv, agentkv, guikv)
  input/               # 입력 축소: channel ablation, focusagent, fastv
  runners/run.py       # 온라인 실행 (BrowserGym/AgentLab)
  runners/replay.py    # 저장된 관찰로 teacher forcing 리플레이
  logging/schema.py    # protocol.yaml의 로그 스키마
  analysis/            # DOM 변화량 분포, paired bootstrap 집계
tests/
results/               # git 제외
```

## 공정 비교 규칙 (반드시 지킨다)

1. 모든 방법은 같은 viewport, 같은 관찰 플래그, 같은 액션 공간(bid), 같은 max_steps, 같은 seed 목록을 쓴다.
2. KV 예산은 `protocol.yaml`의 정의대로 "기억" 구역에만 적용한다. 시스템 프롬프트와 목표(protected 접두)는 모든 방법에서 보호한다.
3. eviction은 스텝 경계(새 관찰을 받은 뒤, 새 prefill 전)에서만 한다.
4. HF 백엔드에서는 `position_ids`를 항상 명시적으로 넘긴다. 베이스라인은 원래 위치를 유지한다.
5. 지연 시간은 같은 백엔드 안에서만 비교한다. 관찰 축소 비용은 스텝 지연에 포함한다.
6. 디코딩은 temperature 0, 같은 `max_new_tokens`를 쓴다.
7. 모든 스텝에 `protocol.yaml`의 로그 스키마를 기록한다. 값이 없으면 null로 두고 필드를 생략하지 않는다.

## 작업 방식

- 새 기능은 `workarena_l1_pilot` 또는 `mm_mind2web`의 `dev_subset`에서 먼저 돌린 뒤 full 실행으로 간다.
- full 실행(WorkArena L1 330 episode, WebArena, WebChoreArena) 전에는 사용자에게 확인을 받는다. GPU 시간과 WebArena 리셋 비용이 크다.
- 결과 숫자는 `results/` 로그에서 계산된 것만 보고한다. 추정치를 결과처럼 쓰지 않는다.
- 외부 라이브러리 동작을 추측하지 않는다. 설치된 소스(site-packages)를 읽어 확인한다.
- 문서와 config 주석은 한국어, 코드와 docstring은 영어로 쓴다.

## 확인이 필요한 것 (추측 금지, 소스로 확인)

- AgentLab에서 OpenAI 호환 vLLM 서버를 쓰는 model args 클래스와 설정 방법 (`src/agentlab/llm/` 확인)
- FocusAgent 구현 위치. 논문에 AgentLab으로 공개했다고 적혀 있다. 이전 이름은 LineRetriever이니 "focus", "retriever"로 검색한다.
- FocusAgent가 쓴 WebArena 381개 test split의 구성 방법
- kvpress가 Qwen3-VL의 언어 모델 부분에 붙는지. 공식 테스트 목록에 VLM이 없다.
- WebChoreArena의 BrowserGym 실행 스크립트, max_steps, `type_main` 실제 값
- Qwen3-VL processor의 시각 토큰 크기(패치·병합)와 DeepStack 주입 층

## 슬래시 명령

- `/check-env`: 패키지, GPU, 환경 변수, 사이트 접속, 모델 서버 점검
- `/run-baseline <baseline_id> <benchmark_id> [run_idx]`: 베이스라인 1개 실행과 요약
- `/report-results`: 결과 집계표(성공률 ± SE, paired bootstrap CI, 토큰·지연·메모리)
