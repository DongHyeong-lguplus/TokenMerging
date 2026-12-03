# config 변경 기록

config 값을 바꿀 때마다 아래 형식으로 한 줄씩 추가한다. 바꾼 값으로 이전 결과와 비교할 수 없게 되면 그 사실도 적는다.

| 날짜 | 파일 | 바꾼 값 | 이유 | 영향받는 결과 |
| --- | --- | --- | --- | --- |
| 2026-12-02 | 전체 | 초기 작성 | 베이스라인·벤치마크 세팅 | 없음 |
| 2026-12-02 | benchmarks.yaml | `common.observation`에 `axtree_scope: full_page`, `axtree_sections: [VIEWPORT, ABOVE, BELOW, HIDDEN]`, `collect_computed_style: true` 추가 (사용자 승인) | 입력 라우팅에서 viewport 밖 element와 시각 신호(색·취소선·테두리)를 쓰기 위해. BrowserGym 0.14.2/AgentLab 0.4.2 기본값이 이미 전체 페이지 AXTree임을 소스로 확인해 주석에 기록 | AXTree 범위는 기본값과 같아 기존 결과 영향 없음. computed style 수집 비용은 스텝 지연에 포함되므로 이후 지연 수치는 이전과 직접 비교하지 않는다(기존 결과: mm_mind2web dev 표는 오프라인이라 해당 없음) |
| 2026-12-02 | input_routing.yaml | 새 파일 (사용자 승인) | 제안 방법의 입력 압축 규칙(DOM 섹션·relevance, 스크린샷 패치 제거 판정, 예산 순서). 베이스라인은 쓰지 않음. `layout_grid.stride`는 TODO | 없음 |
| 2026-12-02 | baselines.yaml | group `ablation` 추가: `dedup_overlap`, `dedup_random`, `dedup_synergy_first`, `drop_stage_layer2`, `drop_stage_layer4` (priority optional, sweep drop_ratio [0.25, 0.5, 0.75]) (사용자 승인) | 패치 제거 판정과 제거 단계의 효과 분리(T13) | 없음 |
| 2026-12-02 | baselines.yaml | ablation에 `guipruner_ssp_like` 추가 (background_grid 선택, dedup_overlap과 같은 개수). drop_stage_layer* 주석에 층 번호·DeepStack 순서 확인 결과 기록 | 사용자가 GUIPruner/Prune4Web류 베이스라인 추가를 요청. 두 논문 모두 공식 코드를 찾지 못해(2026-12-02 검색) GUIPruner SSP만 논문 설명으로 단순 재구현. Prune4Web(LLM이 DOM 점수 프로그램 생성)은 DOM 쪽이라 이번 스크린샷 ablation에 넣지 않음 | 없음 (새 결과는 `mm_mind2web_dev_vpdom`) |
| 2026-12-02 | (결과 id) | 새 벤치마크 변형 `mm_mind2web_dev_vpdom`: mm_mind2web dev_subset + 프롬프트에 viewport DOM 직렬화 추가, HF 백엔드 | 두 채널 중복을 판정하려면 DOM 텍스트가 프롬프트에 있어야 함. 기존 `mm_mind2web_dev`(vLLM, 후보 목록만)와 프롬프트·백엔드가 달라 직접 비교 불가 | 없음 |
| 2026-12-03 | (결과 id) | 새 결과 id `mm_mind2web_dev_vpdom_budget`: `mm_mind2web_dev_vpdom`과 같은 프롬프트·백엔드에, 제거 개수를 전체 시각 토큰 × drop_ratio([0.25, 0.5, 0.75], baselines.yaml sweep)로 고정. 조건 이름 `budget_*`, `dedup_overlap_linkaware`는 스크립트 안에서만 정의했고 config에는 추가하지 않음 | overlap만 지우는 조건은 제거량이 5%라 방법 간 차이가 안 보여서, 같은 예산에서 선택 규칙을 비교 | 없음 (기준 generic_current 출력이 `mm_mind2web_dev_vpdom`과 402/402 동일해 두 표의 수치를 나란히 볼 수 있음) |
| 2026-12-03 | (결과 id) | 새 결과 id `mm_mind2web_dev_vpdom_text`: 같은 프롬프트·백엔드에서 viewport DOM 줄을 지우는 조건(`text_dedup`, `text_random`, `complement`, `complement_random`, `text_and_overlap`, `dom_none`). 판정 임계값은 `mm_mind2web_dev_vpdom` run_config.json에서 읽음. 조건 이름은 스크립트 안에서만 정의, config 변경 없음. `input_routing.yaml`의 `sections.VIEWPORT: full_detail`과 다른 실험 조건임 | 사용자 요청: 시각 토큰뿐 아니라 텍스트 토큰도 중복이면 지워 보기 | 없음 (기준 출력 402/402 동일) |
| 2026-12-03 | (결과 id) | 새 결과 id `mm_mind2web_dev_vpdom_prog`: 같은 프롬프트·백엔드에서 LLM 층 안 다단계 제거(이미지+viewport DOM, 쿼리 쪽 보존). 조건 `prog_<일정>_<점수>_<pool>`과 일정은 스크립트 인자로만 정의, config 변경 없음 | 사용자 요청: FastV처럼 층이 올라갈 때 DOM·이미지를 지우고 층별로 남는 토큰을 쿼리와 함께 확인 | 없음 (기준 출력 402/402 동일) |
| 2026-12-03 | (결과 id) | 새 결과 id `mm_mind2web_dev_vpdom_interleave`: 같은 프롬프트 텍스트에서 이미지 칸을 DOM 줄 뒤로 옮기는 조건(`interleave`, `interleave_crop`, `interleave_only`, `interleave_crop_only`, `block_same_cells`). config 변경 없음 | 사용자 요청: AXTree 사이에 vision embedding을 넣을 수 있는지(embedding 단계·입력 crop 단계) 확인 | 없음 (기준 출력 402/402 동일) |
| 2026-12-03 | (결과 id) | 새 결과 id `mm_mind2web_dev_vpdom_inner`: DOM 머리 토큰 제거(임베딩/텍스트), LLM 2층 앞 DOM 토큰 FastV·무작위·FlashVID 병합, 이미지 FlashVID 이식. 조건은 스크립트 안에서만 정의, config 변경 없음 | 사용자 요청: DOM 내부의 쓸모없는 토큰을 임베딩 단에서 지울 수 있는지, FlashVID 적용 가능성 | 없음 (기준 출력 402/402 동일) |
