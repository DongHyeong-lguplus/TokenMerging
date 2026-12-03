"""Aggregate m2w_inner.py -> results/tables/mm_mind2web_dev_vpdom_inner.{md,csv} (from steps.jsonl).
Image-side FlashVID is also compared with the fixed-budget run at the same 25% retention."""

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
BENCH = "mm_mind2web_dev_vpdom_inner"
ORDER = ["generic_current", "dom_markup_emb", "dom_markup_text", "dom_fastv_L2_k50", "dom_fastv_L2_k25",
         "dom_random_L2_k25", "dom_flashvid_L2_k25", "img_flashvid_v25", "img_flashvid_full", "both_flashvid"]
PAIRS = [("dom_markup_emb", "dom_markup_text"), ("dom_fastv_L2_k25", "dom_random_L2_k25"),
         ("dom_flashvid_L2_k25", "dom_random_L2_k25"), ("dom_flashvid_L2_k25", "dom_fastv_L2_k25")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = B.load(BENCH, args.model, args.run)
    budget = B.load("mm_mind2web_dev_vpdom_budget", args.model, args.run)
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
    out = ["# mm_mind2web_dev_vpdom DOM 내부 축소와 FlashVID 이식", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step",
           f"- DOM 제거 대상(보호 줄의 `[bid] <tag>` 머리 제외) step 평균 {mean(ref, 'n_dom_prunable'):.0f}토큰, "
           f"그중 보호 안 된 줄의 `[bid] <tag attrs>` 머리 {mean(ref, 'n_markup_tokens'):.0f}토큰",
           "- FlashVID: github.com/Fanziyang-v/FlashVID@983cce6을 이식(`src/wac/input/flashvid_ops.py`). 이미지 1장이라 "
           "프레임 간 tree 병합(TSTM)은 해당 없음 → ADTS(예산의 70%) + 나머지 DPC-kNN 군집 평균 병합. "
           "img_flashvid_full은 기본값(vision 25%×1.25, LLM 20층 앞 FastV 30%)",
           "- DOM FlashVID: 2층 직전 DOM hidden state에 같은 ADTS+DPC-kNN 적용(attention = 1층 마지막 토큰 attention)",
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
                      "vis_in": mean(rows, "tok_current_visual"), "vis_final": mean(rows, "n_visual_final"),
                      "compression_ms": st.median(x["compression_ms"] for x in rows[warm:]),
                      "prefill_ms": st.median(x["prefill_ms"] for x in rows[warm:]),
                      "step_ms": st.median(x["step_total_ms"] for x in rows[warm:]), "path": str(p.relative_to(REPO))})
    pct = lambda v: f"{100 * v:.1f}"
    out += ["## 1. 결과표", "",
            "| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | LLM 입력 토큰 | 연산 후 토큰 | 시각 입력 → 최종 | 축소 ms | prefill ms | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['baseline']} | {pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['se'])} | "
                   + ("-" if t["baseline"] == "generic_current" else f"{100 * t['d']:+.1f} [{100 * t['lo']:+.1f}, {100 * t['hi']:+.1f}]")
                   + f" | {pct(t['ele_acc'])} | {pct(t['same_action'])} | {t['tok_in']:.0f} | {t['tok_after']:.0f} | "
                     f"{t['vis_in']:.0f} → {t['vis_final']:.0f} | {t['compression_ms']:.1f} | {t['prefill_ms']:.0f} | {t['step_ms']:.0f} |")
    out += ["", "## 2. 직접 비교 (Step SR 차이, task paired bootstrap)", "", "| A − B | Δ [95% CI] |", "|---|---|"]
    for a_, b_ in PAIRS:
        d, lo, hi = A.paired_bootstrap(A.per_task(runs[a_][1], "step_success"),
                                       A.per_task(runs[b_][1], "step_success"), bs["resamples"], bs["ci"])
        out.append(f"| {a_} − {b_} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    fv = A.per_task(runs["img_flashvid_v25"][1], "step_success")
    out += ["", "## 3. 이미지 FlashVID vs 고정 예산 실험의 같은 25% 유지(시각 880 → 220, 임베딩 단계)", "",
            "| 상대 (mm_mind2web_dev_vpdom_budget, drop_ratio 0.75) | 상대 Step SR | img_flashvid_v25 − 상대 [95% CI] |", "|---|---|---|"]
    for m_ in ["budget_ours", "budget_ssp_like", "budget_fastv", "budget_random"]:
        key = f"{m_}@drop_ratio=0.75"
        if key in budget:
            o = A.per_task(budget[key][1], "step_success")
            d, lo, hi = A.paired_bootstrap(fv, o, bs["resamples"], bs["ci"])
            out.append(f"| {m_} | {pct(mean(budget[key][1], 'step_success'))} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    od = REPO / "results/tables"
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(out))


if __name__ == "__main__":
    main()
