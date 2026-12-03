---
name: report-results
description: results/에 쌓인 실행 로그를 모아 베이스라인 비교표(성공률 ± SE, full 대비 유지율, paired bootstrap 95% CI, 토큰·지연·메모리)를 만든다. 결과를 비교하거나 표를 갱신할 때 사용한다.
---

# 결과 집계

1. `results/registry.csv`와 각 결과 폴더를 읽는다. 로그 스키마 검사를 통과하지 못한 run은 표에서 빼고 따로 나열한다.
2. `python -m wac.analysis.aggregate`를 실행한다 (T9 이전이면 미구현이라고 알리고 멈춘다).
3. 표 구성
   - 행: 베이스라인(sweep 변형 포함), 열: 벤치마크
   - 셀: 성공률 ± SE, 괄호 안에 run 수
   - 별도 열: full_context 대비 성공 유지율, 스텝당 프롬프트 토큰, 평균 기억 길이, TTFT, 스텝 지연, peak GPU 메모리
   - 지연과 처리량은 같은 백엔드끼리만 한 표에 둔다 (vllm 표, hf_stateful 표)
4. 비교 기준 베이스라인 대비 paired bootstrap 95% CI를 계산한다. 기본 기준은 `full_context`와 `generic_current`. 구간이 0을 포함하면 "차이 불명확"으로 표시한다.
5. 표는 `results/tables/`에 Markdown과 CSV로 저장하고, 각 숫자의 원본 로그 경로를 CSV에 함께 남긴다.
6. 요약은 표에 있는 숫자만 쓴다. 추세를 해석할 때는 run 수와 CI를 함께 적는다.
