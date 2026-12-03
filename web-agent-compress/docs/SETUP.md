# 환경 설치

순서대로 진행한다. 각 단계가 끝나면 `/check-env`로 확인한다.
버전은 설치 후 `pip freeze > requirements.lock`으로 고정하고, 실험 중에는 올리지 않는다.

## 0. 기본 환경

```bash
conda create -n wac python=3.11 -y
conda activate wac
cp .env.example .env   # 값을 채운 뒤 `set -a; source .env; set +a`
```

## 1. BrowserGym + AgentLab

```bash
pip install browsergym agentlab          # browsergym = 모든 벤치마크 패키지 포함
playwright install chromium
python -c "import nltk; nltk.download('punkt_tab')"   # WebArena 평가에 필요
```

- 실험 결과 위치는 `AGENTLAB_EXP_ROOT`로 정한다.
- AgentLab은 Ray로 병렬 실행한다. 디버깅할 때는 `n_jobs=1`을 쓴다.

## 2. WorkArena (메인 온라인 벤치마크)

1. Hugging Face에서 `ServiceNow/WorkArena-Instances` 데이터셋 접근을 요청한다. 평가 전용 사용에 동의해야 한다. 승인 대기가 있을 수 있으니 가장 먼저 한다.
2. 승인 후 `huggingface-cli login`으로 로그인한다.
3. `pip install browsergym-workarena` (1단계에서 이미 설치됐을 수 있다).
4. 구버전 방식(개인 ServiceNow PDI)을 써야 하면 `.env`의 `SNOW_INSTANCE_*`를 채우고 `workarena-install`을 실행한다. WorkArena README의 최신 안내를 우선한다.

## 3. WebArena 사이트 (WebChoreArena, WebArena 공용)

1. WebArena의 `environment_docker` README를 따라 shopping, shopping_admin, reddit, gitlab(필요하면 wikipedia, map)을 띄운다. 포트를 직접 정하려면 `gasse/webarena-setup` 스크립트가 편하다.
2. `.env`의 `BASE_URL`과 `WA_*` 변수를 띄운 포트에 맞춘다. 원격 전체 리셋을 지원하지 않으면 `WA_FULL_RESET`은 빈 값으로 둔다.
3. WebArena 일부 평가(`llm_fuzzy_match`)는 OpenAI API를 호출한다. `OPENAI_API_KEY`가 필요하고 비용이 든다.
4. AgentLab은 평가 전에 인스턴스를 자동 리셋한다(약 5분). 다중 인스턴스 평가는 지원하지 않으므로 순차 실행이다.

## 4. WebChoreArena

```bash
git clone https://github.com/WebChoreArena/WebChoreArena third_party/WebChoreArena
```

- 태스크 설정은 `third_party/WebChoreArena/BrowserGym/config_files/`에 있다. 공식 small set은 같은 폴더의 `small_set_ids.txt`다.
- 사이트별로 평가한 뒤 환경을 리셋하고, cross-site 태스크는 리셋 후 마지막에 돌린다.
- 이 저장소의 BrowserGym 연동 방식, max_steps, 평가에 필요한 API 키는 저장소 README와 코드를 읽고 확인한다(TASKS T10).

## 5. Multimodal-Mind2Web (오프라인)

```python
from datasets import load_dataset
ds = load_dataset("osunlp/Multimodal-Mind2Web", split="test_task")   # test_website, test_domain도 있음
```

- 스텝마다 행동 전 페이지의 `raw_html`, `cleaned_html`, `screenshot`이 짝지어 있다.
- 용량이 크니 `HF_HOME`을 넉넉한 디스크로 잡는다.

## 6. 모델과 서버

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct
huggingface-cli download Qwen/Qwen3-VL-32B-Instruct     # 파일럿 결과에 따라
pip install vllm transformers accelerate flash-attn --no-build-isolation
```

vLLM 서버 (텍스트 수준 베이스라인용):

```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --enable-prefix-caching \
  --port 8000
# 이미지 개수 제한 플래그(--limit-mm-per-prompt) 문법은 vLLM 버전마다 다르니 설치 버전 문서를 확인한다
```

- 설치한 vLLM과 transformers 버전이 Qwen3-VL을 지원하는지 먼저 확인한다.
- HF stateful 백엔드는 같은 GPU에 vLLM과 동시에 올리지 않는다. 지연 측정이 오염된다.

## 7. KV 베이스라인 라이브러리

```bash
pip install kvpress
```

- kvpress 공식 테스트 목록에는 VLM이 없다. Qwen3-VL의 언어 모델 부분에 press가 붙는지 TASKS T6에서 확인하고, 안 되면 점수 함수만 가져와 직접 구현한다.
- 선택 베이스라인 AgentKV 코드: https://github.com/LiuTaowen-Tony/agentkv

## 8. 점검

```text
/check-env
```
