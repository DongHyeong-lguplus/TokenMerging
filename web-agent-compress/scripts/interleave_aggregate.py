"""Aggregate m2w_interleave.py -> results/tables/mm_mind2web_dev_vpdom_interleave.{md,csv} (from steps.jsonl)."""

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
BENCH = "mm_mind2web_dev_vpdom_interleave"
ORDER = ["generic_current", "interleave", "interleave_crop", "interleave_only", "interleave_crop_only",
         "block_same_cells"]
PAIRS = [("interleave", "generic_current"), ("interleave_crop", "interleave"),
         ("interleave_only", "block_same_cells"), ("interleave_crop_only", "interleave_only"),
         ("interleave_crop_only", "block_same_cells")]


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
    mean = lambda rows, f: float(np.mean([x[f] for x in rows]))
    out = ["# mm_mind2web_dev_vpdom 이미지 패치를 DOM 줄 사이에 넣기 (interleave)", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step",
           "- 칸 배정: 칸 중심을 포함하는 가장 작은 DOM 줄 element. 배정 안 된 칸(residual)은 원래 자리(텍스트 앞) 이미지 블록",
           "- M-RoPE: element 칸 묶음마다 get_rope_index의 이미지 규칙(시작 = 현재 텍스트 위치, 묶음 사각형 기준 (h, w), "
           "끝나면 max(h, w)만큼 진행). 기준 조건은 수동 구성 = processor 결과(input_ids·position_ids·embeds)임을 매 step assert",
           "- vision embedding 단계(interleave*): 전체 크롭을 한 번 인코딩한 패치 특징을 옮김. "
           "입력 단계 crop(interleave_crop*): element 칸 사각형을 잘라 따로 인코딩(작은 crop 확대 방지, 칸 수 동일)",
           "- 로그 스키마 검사: " + ("통과" if not problems else "; ".join(problems)),
           f"- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 {same}/{n} step 액션 동일",
           f"- 칸 구성(step 평균): DOM 줄에 배정 {mean(ref, 'n_cells_in_lines'):.0f} / residual {mean(ref, 'n_cells_residual'):.0f} "
           f"(전체 {mean(ref, 'n_visual_total'):.0f}), 묶음 수 {mean(ref, 'n_line_groups'):.1f}",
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
                      "op_f1": mean(rows, "op_f1"), "valid": mean(rows, "action_valid"),
                      "same_action": float(np.mean([by[u]["action"] == ref_by[u]["action"] for u in ref_by])),
                      "vis": mean(rows, "tok_current_visual"), "prompt": mean(rows, "tok_prompt_total"),
                      "encoder_ms": st.median(x["encoder_ms"] for x in rows[warm:]),
                      "prefill_ms": st.median(x["prefill_ms"] for x in rows[warm:]),
                      "step_ms": st.median(x["step_total_ms"] for x in rows[warm:]), "path": str(p.relative_to(REPO))})
    pct = lambda v: f"{100 * v:.1f}"
    out += ["## 1. 결과표", "",
            "| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | Op F1 | 형식 유효 | ref와 같은 액션 | 시각 토큰 | 프롬프트 토큰 | encoder ms | prefill ms | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['baseline']} | {pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['se'])} | "
                   + ("-" if t["baseline"] == "generic_current" else f"{100 * t['d']:+.1f} [{100 * t['lo']:+.1f}, {100 * t['hi']:+.1f}]")
                   + f" | {pct(t['ele_acc'])} | {pct(t['op_f1'])} | {pct(t['valid'])} | {pct(t['same_action'])} | "
                     f"{t['vis']:.0f} | {t['prompt']:.0f} | {t['encoder_ms']:.0f} | {t['prefill_ms']:.0f} | {t['step_ms']:.0f} |")
    out += ["", "## 2. 직접 비교 (Step SR 차이, task paired bootstrap)", "", "| A − B | Δ [95% CI] |", "|---|---|"]
    for a_, b_ in PAIRS:
        d, lo, hi = A.paired_bootstrap(A.per_task(runs[a_][1], "step_success"),
                                       A.per_task(runs[b_][1], "step_success"), bs["resamples"], bs["ci"])
        out.append(f"| {a_} − {b_} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
    out += ["", "## 3. 페이지 유형별 Step SR (step 평균)", "", "| 유형 | step | " + " | ".join(ORDER) + " |",
            "|---|---|" + "---|" * len(ORDER)]
    import json
    pt = {}
    for u in ref_by:
        pt[u] = None
    # page type from the patch-drop run (same steps)
    for x in old:
        pt[x["action_uid"]] = x["page_type"]
    for ty in ["body", "form", "table", "image"]:
        uids = {u for u, v in pt.items() if v == ty}
        out.append(f"| {ty} | {len(uids)} | " + " | ".join(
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
