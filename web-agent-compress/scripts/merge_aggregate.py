"""Aggregate m2w_merge.py -> results/tables/mm_mind2web_dev_vpdom_merge.{md,csv} (from steps.jsonl).
Merging is also compared with the select/drop conditions of the inner run (same prompts, same prunable set)."""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

import numpy as np
import yaml

import patchdrop_aggregate as A
import patchdrop_budget_aggregate as B

REPO = Path(__file__).resolve().parents[1]
BENCH = "mm_mind2web_dev_vpdom_merge"
ORDER = ["generic_current", "dom_dpc_L0_k25", "dom_dpc_L2_k25", "dom_dpc_L2_k50", "dom_line_L0_k25",
         "dom_line_L2_k25", "dom_line_L2_k50", "markup_line_L2_k25"]
PAIRS = [("dom_line_L2_k25", "dom_dpc_L2_k25"), ("dom_line_L0_k25", "dom_dpc_L0_k25"),
         ("dom_line_L2_k25", "dom_line_L0_k25"), ("dom_dpc_L2_k25", "dom_dpc_L0_k25"),
         ("dom_line_L2_k50", "dom_line_L2_k25"), ("dom_dpc_L2_k50", "dom_dpc_L2_k25")]
INNER = ["dom_random_L2_k25", "dom_fastv_L2_k25", "dom_flashvid_L2_k25", "dom_markup_emb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = B.load(BENCH, args.model, args.run)
    inner = B.load("mm_mind2web_dev_vpdom_inner", args.model, args.run)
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
    out = ["# mm_mind2web_dev_vpdom DOM 토큰 병합(merging)", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step. 이미지는 그대로",
           f"- 병합 대상 = inner 실험과 같은 DOM 제거 대상(보호 줄의 `[bid] <tag>` 머리 제외), step 평균 "
           f"{mean(ref, 'n_dom_prunable'):.0f}토큰",
           "- dpc: 대상 전체를 DPC-kNN으로 군집화, 군집 평균을 군집 중심 토큰 위치에 둔다(FlashVID 병합, ADTS 선택 없음)",
           "- line: DOM 줄마다 대상 토큰을 round(k·n)개 연속 조각으로 나눠 조각 평균을 조각의 마지막 토큰 위치에 둔다",
           "- L0 = 입력 임베딩 단계, L2 = LLM 2층 직전 hidden state. k = 대상 토큰 중 남기는 비율",
           "- markup_line_L2_k25: 보호 안 된 줄의 `[bid] <tag attrs>` 머리를 임베딩 단계에서 지우고(dom_markup_emb), "
           "남은 토큰을 2층 앞에서 줄마다 원래 길이의 25% 개수로 line 병합",
           "- 로그 스키마 검사: " + ("통과" if not problems else "; ".join(problems)),
           f"- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 {same}/{n} step 액션 동일",
           f"- 지연은 첫 {warm} step 제외 중앙값, CI는 task 단위 paired bootstrap {bs['resamples']}회", ""]
    ref_sr = A.per_task(ref, "step_success")
    table = []
    for b in ORDER:
        if b not in runs:
            continue
        p, rows = runs[b]
        by = {x["action_uid"]: x for x in rows}
        sr = A.per_task(rows, "step_success")
        m, se = A.mean_se(sr.values())
        d, lo, hi = A.paired_bootstrap(sr, ref_sr, bs["resamples"], bs["ci"]) if b != "generic_current" else (0, 0, 0)
        table.append({"baseline": b, "step_sr_micro": mean(rows, "step_success"), "step_sr": m, "se": se,
                      "d": d, "lo": lo, "hi": hi, "ele_acc": mean(rows, "element_correct"),
                      "same_action": float(np.mean([by[u]["action"] == ref_by[u]["action"] for u in ref_by])),
                      "tok_in": mean(rows, "tok_prompt_total"), "tok_after": mean(rows, "n_prompt_after_ops"),
                      "compression_ms": st.median(x["compression_ms"] for x in rows[warm:]),
                      "prefill_ms": st.median(x["prefill_ms"] for x in rows[warm:]),
                      "step_ms": st.median(x["step_total_ms"] for x in rows[warm:]), "path": str(p.relative_to(REPO))})
    out += ["## 1. 결과표", "",
            "| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | LLM 입력 토큰 | 연산 후 토큰 | 축소 ms | prefill ms | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['baseline']} | {pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['se'])} | "
                   + ("-" if t["baseline"] == "generic_current" else ci(t["d"], t["lo"], t["hi"]))
                   + f" | {pct(t['ele_acc'])} | {pct(t['same_action'])} | {t['tok_in']:.0f} | {t['tok_after']:.0f} | "
                     f"{t['compression_ms']:.1f} | {t['prefill_ms']:.0f} | {t['step_ms']:.0f} |")
    out += ["", "## 2. 병합 조건끼리 (Step SR 차이, task paired bootstrap)", "", "| A − B | Δ [95% CI] |", "|---|---|"]
    for a_, b_ in PAIRS:
        out.append(f"| {a_} − {b_} | " + ci(*A.paired_bootstrap(A.per_task(runs[a_][1], "step_success"),
                                                                 A.per_task(runs[b_][1], "step_success"),
                                                                 bs["resamples"], bs["ci"])) + " |")
    out += ["", "## 3. 병합 vs 선택·삭제 (`mm_mind2web_dev_vpdom_inner`, 같은 프롬프트·같은 대상)", "",
            "| 병합 조건 | 상대 (inner) | 상대 Step SR | 병합 − 상대 [95% CI] |", "|---|---|---|---|"]
    for a_ in ["dom_line_L2_k25", "dom_dpc_L2_k25", "markup_line_L2_k25"]:
        for o in INNER:
            if o not in inner:
                continue
            d = A.paired_bootstrap(A.per_task(runs[a_][1], "step_success"), A.per_task(inner[o][1], "step_success"),
                                   bs["resamples"], bs["ci"])
            out.append(f"| {a_} | {o} | {pct(mean(inner[o][1], 'step_success'))} | {ci(*d)} |")
    od = REPO / "results/tables"
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(out))


if __name__ == "__main__":
    main()
