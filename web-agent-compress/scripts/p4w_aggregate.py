"""Aggregate m2w_prune4web.py -> results/tables/mm_mind2web_dev_vpdom_p4w.{md,csv} (from steps.jsonl + p4w_aux.jsonl)."""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
import yaml

import patchdrop_aggregate as A
import patchdrop_budget_aggregate as B

REPO = Path(__file__).resolve().parents[1]
BENCH = "mm_mind2web_dev_vpdom_p4w"
ORDER = ["generic_current", "p4w_cand20", "p4w_cand20_dom20", "p4w_full", "random_cand20"]
PAIRS = [("p4w_cand20", "random_cand20"), ("p4w_cand20_dom20", "p4w_cand20"), ("p4w_full", "p4w_cand20_dom20")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = B.load(BENCH, args.model, args.run)
    aux = [json.loads(l) for l in (REPO / "results" / BENCH / "p4w_aux.jsonl").open()]
    ref = runs["generic_current"][1]
    ref_by = {r["action_uid"]: r for r in ref}
    n = len(ref)
    fields = A.schema_fields(proto)
    problems = [f"{b}: missing {sorted(m)}" for b, (_, rows) in runs.items()
                if (m := {f for r in rows for f in fields if f not in r})]
    problems += [f"{b}: {len(rows)} steps" for b, (_, rows) in runs.items() if len(rows) != n]
    old = B.load("mm_mind2web_dev_vpdom", args.model, args.run)["generic_current"][1]
    same = sum(o["action"] == ref_by[o["action_uid"]]["action"] for o in old if o["action_uid"] in ref_by)
    mean = lambda rows, f: float(np.mean([x[f] for x in rows]))
    pct = lambda v: f"{100 * v:.1f}"
    ci = lambda d, lo, hi: f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    has_gold = [x for x in ref if x["gold_in_candidates"]]
    gold_ids = {x["action_uid"] for x in has_gold}
    ax_g = [x for x in aux if x["action_uid"] in gold_ids]
    dom_g = [k for x in aux for k in x["gold_dom_kept"]]
    out = ["# mm_mind2web_dev_vpdom Prune4Web (zero-shot 재현)", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step. "
           "planner·filter·grounder 모두 같은 Qwen3-VL-8B, 학습 없음",
           "- 논문 arXiv 2511.21398 (AAAI 2026), 공식 코드 미공개 → Algorithm 1 + 부록 zero-shot 프롬프트로 재구현. "
           "α=1.0/0.8/0.6/0.4, β=1.0/0.7/0.3, θ=0.8은 우리가 정한 값(논문에 수치 없음)",
           f"- planner JSON 파싱 성공 {pct(np.mean([x['plan_ok'] for x in aux]))}%, keyword_weights 파싱 성공 "
           f"{pct(np.mean([x['kw_ok'] for x in aux]))}%, step 평균 키워드 {np.mean([len(x['keyword_weights']) for x in aux]):.1f}개",
           f"- 정답이 후보 50개에 있는 {len(ax_g)} step 기준 정답 recall@20: Prune4Web "
           f"{pct(np.mean([x['gold_cand_recall'] for x in ax_g]))}%, random {pct(np.mean([x['random_gold_recall'] for x in ax_g]))}%",
           f"- 정답 element가 viewport DOM 줄로 있는 경우({len(dom_g)}줄) 상위 20줄에 남은 비율 {pct(np.mean(dom_g)) if dom_g else '-'}%",
           f"- planner+filter 생성 토큰 step 평균 입력 {np.mean([x['plan_tokens_in'] + x['filter_tokens_in'] for x in aux]):.0f} / "
           f"생성 {np.mean([x['plan_tokens_gen'] + x['filter_tokens_gen'] for x in aux]):.0f}, 시간 중앙값 "
           f"{st.median(x['p4w_ms'] for x in aux[warm:]):.0f} ms (step 지연의 축소 ms에 포함)",
           "- 로그 스키마 검사: " + ("통과" if not problems else "; ".join(problems)),
           f"- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 {same}/{n} step 액션 동일",
           f"- 지연은 첫 {warm} step 제외 중앙값, CI는 task 단위 paired bootstrap {bs['resamples']}회", ""]
    ref_sr = A.per_task(ref, "step_success")
    table = []
    for b in ORDER:
        p, rows = runs[b]
        by = {x["action_uid"]: x for x in rows}
        sr = A.per_task(rows, "step_success")
        m, se = A.mean_se(sr.values())
        d, lo, hi = A.paired_bootstrap(sr, ref_sr, bs["resamples"], bs["ci"]) if b != "generic_current" else (0, 0, 0)
        table.append({"baseline": b, "step_sr_micro": mean(rows, "step_success"), "step_sr": m, "se": se,
                      "d": d, "lo": lo, "hi": hi, "ele_acc": mean(rows, "element_correct"),
                      "gold_in_cands": mean(rows, "gold_in_candidates"),
                      "same_action": float(np.mean([by[u]["action"] == ref_by[u]["action"] for u in ref_by])),
                      "n_cands": mean(rows, "n_candidates"), "dom_lines": mean(rows, "n_dom_lines"),
                      "tok_grounding": mean(rows, "tok_prompt_total"),
                      "tok_total": mean(rows, "tok_prompt_total") + mean(rows, "aux_tokens_in"),
                      "compression_ms": st.median(x["compression_ms"] for x in rows[warm:]),
                      "prefill_ms": st.median(x["prefill_ms"] for x in rows[warm:]),
                      "step_ms": st.median(x["step_total_ms"] for x in rows[warm:]), "path": str(p.relative_to(REPO))})
    out += ["## 1. 결과표", "",
            "| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | 정답이 후보에 있음 | ref와 같은 액션 | 후보 수 | DOM 줄 | grounding 입력 토큰 | 전체 입력 토큰(+planner/filter) | 축소 ms | prefill ms | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['baseline']} | {pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['se'])} | "
                   + ("-" if t["baseline"] == "generic_current" else ci(t["d"], t["lo"], t["hi"]))
                   + f" | {pct(t['ele_acc'])} | {pct(t['gold_in_cands'])} | {pct(t['same_action'])} | {t['n_cands']:.0f} | "
                     f"{t['dom_lines']:.1f} | {t['tok_grounding']:.0f} | {t['tok_total']:.0f} | {t['compression_ms']:.0f} | "
                     f"{t['prefill_ms']:.0f} | {t['step_ms']:.0f} |")
    out += ["", "## 2. 직접 비교 (Step SR 차이, task paired bootstrap)", "", "| A − B | Δ [95% CI] |", "|---|---|"]
    for a_, b_ in PAIRS:
        out.append(f"| {a_} − {b_} | " + ci(*A.paired_bootstrap(A.per_task(runs[a_][1], "step_success"),
                                                                 A.per_task(runs[b_][1], "step_success"),
                                                                 bs["resamples"], bs["ci"])) + " |")
    od = REPO / "results/tables"
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(out))


if __name__ == "__main__":
    main()
