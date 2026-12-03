# 받아 둔 벤치마크 데이터 (2026-12-03)

입력 압축 실험용으로, 웹 구조(HTML·DOM·AXTree·bbox)와 스크린샷이 함께 있는 것을 우선했다.
아직 `configs/benchmarks.yaml`에 등록하지 않았다. 등록하려면 사용자 확인이 필요하다.

## 위치

- 공유 HF 캐시(`~/.cache/huggingface`)는 root 소유라 일반 사용자로 쓸 수 없다. 새 데이터는 프로젝트 데이터 디렉터리 `~/.cache/web-agent-compress-experiments/hf`(컨테이너 `/data/hf`, `HF_HOME=/data/hf`)에 받았다.
- 내려받기 스크립트는 `scripts/fetch_benchmarks.py`, 받은 revision 목록은 `~/.cache/web-agent-compress-experiments/benchmarks/manifest.json`에 있다.
- 온라인 벤치마크 코드·설정은 `~/.cache/web-agent-compress-experiments/benchmarks/<repo>`에 받았다(shallow clone, 사이트 Docker 이미지는 받지 않음).

## 오프라인 데이터

| 데이터 | revision | 크기 | 내용 | 상태 |
| --- | --- | --- | --- | --- |
| osunlp/Multimodal-Mind2Web | `1b4c6a8c` | 5.6 GB | test_task / test_website / test_domain, 스텝별 cleaned HTML + 전체 페이지 스크린샷 + 후보 bbox | 이미 있음(공유 HF 캐시). 지금까지 실험은 test_task 50 task. train split은 받지 않음 |
| McGill-NLP/WebLINX | `a30ff2cb` | 0.53 GB | 대화형 웹 탐색 턴 단위(정리된 HTML, 후보, 액션). split: train, valid, test_iid/web/geo/cat/vis | 완료. **스크린샷 없음** |
| visualwebbench/VisualWebBench | `9dace8ac` | 1.18 GB | 웹 스크린샷 + 7개 과제(web_caption, webqa, heading_ocr, element_ocr, element_ground, action_prediction, action_ground). element bbox 있음, DOM 없음 | 완료 |
| McGill-NLP/WebLINX-full | `36ef9f79` | (일부) | 데모별 스크린샷, HTML 페이지, bbox, replay.json. valid + test_iid(200 데모, 동영상 제외, 약 15 GB 추정)만 받으려 함 | **중단**: 저장소 파일이 10만 개라 익명 요청 제한(HTTP 429)에 계속 걸림. 6개 데모만 받음. HF 토큰으로 로그인한 뒤 다시 실행해야 함 |

## 온라인 벤치마크 (코드·설정만)

| 저장소 | commit | 비고 |
| --- | --- | --- |
| web-arena-x/webarena | `dce04686` | 사이트 Docker 이미지 별도(수십~수백 GB) |
| web-arena-x/visualwebarena | `89f5af29` | 이미지가 필요한 과제. classifieds·shopping·reddit 사이트 Docker 별도 |
| WebChoreArena/WebChoreArena | `542abc53` | `BrowserGym/config_files/test_*.raw.json`, WebArena 사이트 사용(T10) |
| ServiceNow/WorkArena | `e8851309` | 실행에는 ServiceNow 인스턴스와 gated HF 데이터 `ServiceNow/WorkArena-Instances` 승인이 필요 |
| McGill-NLP/weblinx | `9a7e814f` | WebLINX 로더·평가 코드 |
| VisualWebBench/VisualWebBench | `5840afaa` | 평가 코드 |

## 받지 않은 것과 이유

- gated(로그인·약관 동의 필요): `ServiceNow/WorkArena-Instances`, `osunlp/Online-Mind2Web`. 이 머신에 HF 토큰이 없음
- DOM 없이 스크린샷만 있음: GUIAct(16.5 GB), OmniACT, ScreenSpot 계열
- 텍스트 학습 데이터: AgentTrek(스크린샷 없음)
- WebLINX-full의 나머지 test split(test_web/geo/cat/vis, 약 95 GB): 요청 시
