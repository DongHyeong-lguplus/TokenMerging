---
name: run-baseline
description: configs/baselines.yaml의 베이스라인 하나를 configs/benchmarks.yaml의 벤치마크에서 실행하고 결과를 요약한다. 사용법은 /run-baseline <baseline_id> <benchmark_id> [run_idx].
disable-model-invocation: true
---

# 베이스라인 실행

인자: baseline_id = `$0`, benchmark_id = `$1`, run_idx = `$2` (비어 있으면 0)

## 1. 실행 전 확인

1. `configs/baselines.yaml`에 `$0`, `configs/benchmarks.yaml`에 `$1`이 있는지 확인한다. 없으면 가능한 id 목록을 보여 주고 멈춘다.
2. `python -m wac.config --show --baseline $0 --benchmark $1`로 최종 설정(참조가 풀린 값)을 출력해 사용자에게 보여 준다.
3. 최종 설정에 `TODO` 값이 있으면 멈추고 무엇을 채워야 하는지 알린다.
4. 해당 베이스라인 구현이 아직 없으면(`docs/TASKS.md`의 해당 T가 미완료) 실행하지 말고 그 사실을 알린다.
5. `$1`이 pilot이나 dev_subset이 아니면(예: `workarena_l1`, `webarena_test`, `webchorearena_memory`):
   - 같은 베이스라인의 pilot 결과가 `results/`에 있는지 확인한다. 없으면 pilot부터 돌리자고 제안하고 멈춘다.
   - 예상 episode 수와 대략의 소요 시간을 알리고 사용자 확인을 받는다.
6. `results/$1/$0/<model>/run<run_idx>`가 이미 있으면 덮어쓰지 말고 사용자에게 묻는다.

## 2. 실행

```bash
python -m wac.runners.run --baseline $0 --benchmark $1 --run <run_idx>
```

`<run_idx>`에는 세 번째 인자를 넣고, 비어 있으면 0을 넣는다.

- 오래 걸리면 백그라운드로 돌리고, 진행 상황은 로그 파일로 확인한다.
- 실패한 episode는 재시도하지 말고 목록으로 남긴다. 재실행은 사용자가 정한다.

## 3. 실행 후 검사

- 모든 스텝 로그가 `protocol.yaml`의 스키마를 만족하는지 검사한다.
- kv 그룹이면 기억 길이 ≤ 예산, protected 접두 보존, eviction이 스텝 경계에서만 일어났는지 확인한다.
- 검사에 실패하면 결과를 요약하지 말고 실패 내용을 보고한다.

## 4. 요약

다음을 표로 보고한다. 모든 숫자는 로그에서 계산한다.

- 성공률 ± SE, episode 수, 실패·중단 episode 수
- 평균 스텝 수, 스텝당 평균 프롬프트 토큰(구역별), 평균 캐시 길이
- TTFT, 스텝 지연(축소 비용 포함), peak GPU 메모리
- full_context 결과가 있으면 성공 유지율

마지막에 `results/registry.csv`에 한 줄을 추가한다: 날짜, baseline, benchmark, model, run_idx, 성공률, 결과 경로.
