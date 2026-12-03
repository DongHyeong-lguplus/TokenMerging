"""Aggregate the text-side dedup run (m2w_textdedup.py) -> results/tables/mm_mind2web_dev_vpdom_text.{md,csv}.
All numbers are computed from steps.jsonl."""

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
BENCH = "mm_mind2web_dev_vpdom_text"
ORDER = ["generic_current", "text_dedup", "text_random", "complement", "complement_random", "text_and_overlap",
         "dom_none"]
PAIRS = [("text_dedup", "text_random"), ("complement", "complement_random"), ("complement", "text_and_overlap"),
         ("complement", "text_dedup"), ("text_dedup", "dom_none")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = B.load(BENCH, args.model, args.run)
    ref = runs["generic_current"][1]
    ref_by = {r["action_uid"]: r for r in ref}
    n = len(ref)
    fields = A.schema_fields(proto)
    problems = [f"{b}: missing {sorted(m)}" for b, (_, rows) in runs.items()
                if (m := {f for r in rows for f in fields if f not in r})]
    problems += [f"{b}: {len(rows)} steps" for b, (_, rows) in runs.items() if len(rows) != n]
    old = B.load("mm_mind2web_dev_vpdom", args.model, args.run)["generic_current"][1]
    same = sum(o["action"] == ref_by[o["action_uid"]]["action"] for o in old if o["action_uid"] in ref_by)

    out = ["# mm_mind2web_dev_vpdom 텍스트 쪽 중복 제거", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step",
           "- 줄이는 대상은 프롬프트의 viewport DOM 구역뿐. 후보 목록(액션 공간)과 interactive element·후보의 줄은 지우지 않음",
           "- 로그 스키마 검사: " + ("통과" if not problems else "; ".join(problems)),
           f"- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 {same}/{n} step 액션 동일",
           f"- 지연은 첫 {warm} step 제외 중앙값. CI는 task 단위 paired bootstrap {bs['resamples']}회",
           f"- 원자료: `results/{BENCH}/<조건>/{args.model}/run{args.run}/steps.jsonl`", ""]

    mean = lambda rows, f: float(np.mean([x[f] for x in rows]))
    out += ["## 0. viewport DOM 구성 (step 평균)", "",
            f"- DOM 줄 {mean(ref, 'n_dom_lines'):.1f}개 / {mean(ref, 'tok_dom_total'):.0f} 토큰 "
            f"(전체 프롬프트 {mean(ref, 'tok_prompt_total'):.0f} 토큰 중)",
            f"- 보호 줄(interactive·후보) {mean(ref, 'n_dom_protected'):.1f}개",
            f"- 스크린샷과 중복 판정된 줄 {mean(ref, 'n_dom_redundant'):.1f}개 / {mean(ref, 'tok_dom_redundant'):.0f} 토큰 "
            f"(DOM 토큰의 {100 * sum(x['tok_dom_redundant'] for x in ref) / sum(x['tok_dom_total'] for x in ref):.1f}%)",
            ""]

    ref_sr = A.per_task(ref, "step_success")
    table = []
    pct = lambda v: f"{100 * v:.1f}"
    for b in ORDER:
        if b not in runs:
            continue
        p, rows = runs[b]
        by = {x["action_uid"]: x for x in rows}
        sr = A.per_task(rows, "step_success")
        m, se = A.mean_se(sr.values())
        d, lo, hi = A.paired_bootstrap(sr, ref_sr, bs["resamples"], bs["ci"]) if b != "generic_current" else (0, 0, 0)
        table.append({
            "baseline": b, "n_steps": len(rows), "step_sr_micro": mean(rows, "step_success"), "step_sr": m,
            "step_sr_se": se, "d_sr": d, "d_lo": lo, "d_hi": hi, "ele_acc": mean(rows, "element_correct"),
            "same_action": float(np.mean([by[u]["action"] == ref_by[u]["action"] for u in ref_by])),
            "dom_tok_dropped": mean(rows, "tok_dom_dropped"), "vis_dropped": mean(rows, "n_visual_dropped"),
            "prompt_tok": mean(rows, "tok_prompt_total"),
            "prefill_ms": st.median(x["prefill_ms"] for x in rows[warm:]),
            "compression_ms": st.median(x["compression_ms"] for x in rows[warm:]),
            "step_ms": st.median(x["step_total_ms"] for x in rows[warm:]), "path": str(p.relative_to(REPO)),
        })
    out += ["## 1. 결과표", "",
            "| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | 지운 DOM 토큰 | 지운 시각 토큰 | 프롬프트 토큰 | prefill ms | 축소 ms | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['baseline']} | {pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['step_sr_se'])} | "
                   + ("-" if t["baseline"] == "generic_current" else
                      f"{100 * t['d_sr']:+.1f} [{100 * t['d_lo']:+.1f}, {100 * t['d_hi']:+.1f}]")
                   + f" | {pct(t['ele_acc'])} | {pct(t['same_action'])} | {t['dom_tok_dropped']:.0f} | "
                     f"{t['vis_dropped']:.0f} | {t['prompt_tok']:.0f} | {t['prefill_ms']:.0f} | "
                     f"{t['compression_ms']:.1f} | {t['step_ms']:.0f} |")
    out += ["", "## 2. 조건 간 직접 비교 (Step SR 차이, task paired bootstrap)", "", "| A − B | Δ [95% CI] |", "|---|---|"]
    for a_, b_ in PAIRS:
        d, lo, hi = A.paired_bootstrap(A.per_task(runs[a_][1], "step_success"),
                                       A.per_task(runs[b_][1], "step_success"), bs["resamples"], bs["ci"])
        out.append(f"| {a_} − {b_} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")

    out += ["", "## 3. 페이지 유형별 Step SR (step 평균)", "",
            "| 유형 | step | 중복 DOM 토큰 비율 | " + " | ".join(ORDER) + " |", "|---|---|---|" + "---|" * len(ORDER)]
    for ty in ["body", "form", "table", "image"]:
        uids = {x["action_uid"] for x in ref if x["page_type"] == ty}
        sub = [x for x in ref if x["action_uid"] in uids]
        ratio = sum(x["tok_dom_redundant"] for x in sub) / max(sum(x["tok_dom_total"] for x in sub), 1)
        out.append(f"| {ty} | {len(uids)} | {100 * ratio:.1f}% | " + " | ".join(
            pct(np.mean([x["step_success"] for x in runs[b][1] if x["action_uid"] in uids])) for b in ORDER) + " |")

    od = REPO / "results/tables"
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(out))


if __name__ == "__main__":
    main()
