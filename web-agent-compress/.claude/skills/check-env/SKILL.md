---
name: check-env
description: 실험 환경(패키지, GPU, 환경 변수, WebArena·WorkArena 접속, 모델 서버)을 점검하고 OK/FAIL 표로 보고한다. 실험을 시작하기 전이나 환경 문제가 의심될 때 사용한다.
---

# 환경 점검

아래 항목을 순서대로 확인하고, 마지막에 `항목 | 상태 | 값 또는 오류 | 고칠 방법` 표 하나로 보고한다.
문제를 발견해도 사용자 확인 없이 패키지를 설치하거나 설정 파일을 고치지 않는다.

## 1. 기본

- `python --version` (3.11 권장)
- `nvidia-smi`로 GPU 모델, 개수, 메모리
- `pip show browsergym agentlab browsergym-workarena kvpress vllm transformers torch` 버전
- `requirements.lock` 존재 여부

## 2. 환경 변수

- `.env.example`에 있는 키가 현재 셸에 설정됐는지 확인한다. 값은 출력하지 말고 설정 여부만 보고한다.
- `WA_FULL_RESET`은 비어 있어도 OK.

## 3. 브라우저와 사이트

- `python -c "from playwright.sync_api import sync_playwright"`가 되는지, chromium이 설치됐는지
- `WA_SHOPPING`, `WA_SHOPPING_ADMIN`, `WA_REDDIT`, `WA_GITLAB`에 HTTP 요청을 보내 응답 코드를 확인한다
- WorkArena: `import browsergym.workarena`가 되는지, HF 로그인 상태(`huggingface-cli whoami`)

## 4. 데이터

- `osunlp/Multimodal-Mind2Web`의 `test_task` split이 로컬 캐시에 있는지 (없으면 다운로드 필요라고만 보고)
- `third_party/WebChoreArena/BrowserGym/config_files/` 존재 여부

## 5. 모델 서버

- `VLLM_BASE_URL`의 `/models` 엔드포인트가 응답하는지, 서빙 중인 모델 id가 `VLLM_MODEL`과 같은지
- HF stateful 백엔드용 모델이 같은 GPU에 vLLM과 함께 올라가 있지 않은지

## 6. config

- `python -m wac.config --validate`가 있으면 실행한다 (T1 이전이면 "미구현"으로 표시)
