"""Aggregate the fixed-budget patch-drop run (m2w_patchdrop.py --mode budget).

Writes results/tables/mm_mind2web_dev_vpdom_budget.{md,csv}. All numbers are computed from steps.jsonl.
Also checks that this run's generic_current reproduces the ratio run's generic_current (same prompt/backend).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

import patchdrop_aggregate as A

REPO = Path(__file__).resolve().parents[1]
BENCH = "mm_mind2web_dev_vpdom_budget"
METHODS = ["budget_ours", "budget_ours_linkaware", "budget_ssp_like", "budget_fastv", "budget_random"]


def load(bench, model, run):
    runs = {}
    for p in sorted((REPO / "results" / bench).glob(f"*/{model}/run{run}/steps.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        if rows:
            runs[rows[0]["baseline"]] = (p, rows)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = load(BENCH, args.model, args.run)
    ref_rows = runs["generic_current"][1]
    ref_by = {r["action_uid"]: r for r in ref_rows}
    n = len(ref_rows)
    fields = A.schema_fields(proto)
    problems = []
    for b, (p, rows) in runs.items():
        miss = {f for r in rows for f in fields if f not in r}
        if miss:
            problems.append(f"{b}: missing {sorted(miss)}")
        if len(rows) != n:
            problems.append(f"{b}: {len(rows)} steps (ref {n})")
        bad = [r for r in rows if r["drop_ratio"] is not None and b.startswith("budget_")
               and r["n_visual_dropped"] != round(r["drop_ratio"] * r["n_visual_total"])]
        if bad:
            problems.append(f"{b}: {len(bad)} steps with wrong drop count")

    # reproducibility vs. the ratio run's reference
    old = load("mm_mind2web_dev_vpdom", args.model, args.run).get("generic_current")
    repro = "비교 대상 없음"
    if old:
        ob = {r["action_uid"]: r for r in old[1]}
        same = sum(ob[u]["action"] == r["action"] for u, r in ref_by.items() if u in ob)
        repro = f"{same}/{len(ref_by)} step 액션 동일 ({old[0].relative_to(REPO)})"

    out = ["# mm_mind2web_dev_vpdom 고정 예산 패치 제거", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step. "
           "drop_ratio = 전체 시각 토큰 중 지운 비율(임베딩 단계, FastV만 layer 2 전)",
           f"- 로그 스키마·제거 개수 검사: " + ("통과" if not problems else "; ".join(problems)),
           f"- 기준(generic_current) 재현성: 비율 실험 run과 {repro}",
           f"- 지연 통계는 첫 {warm} step 제외. CI는 task 단위 paired bootstrap {bs['resamples']}회",
           f"- 원자료: `{(REPO / 'results' / BENCH).relative_to(REPO)}/<조건>/{args.model}/run{args.run}/steps.jsonl`", ""]

    ref_sr = A.per_task(ref_rows, "step_success")
    table = []
    for b, (p, rows) in runs.items():
        base, r = A.split_name(b)
        by = {x["action_uid"]: x for x in rows}
        sr = A.per_task(rows, "step_success")
        m, se = A.mean_se(sr.values())
        d, lo, hi = A.paired_bootstrap(sr, ref_sr, bs["resamples"], bs["ci"]) if b != "generic_current" else (0, 0, 0)
        lat = [x["step_total_ms"] for x in rows[warm:]]
        table.append({
            "baseline": b, "method": base, "drop_ratio": r, "n_steps": len(rows),
            "step_sr": m, "step_sr_se": se, "d_sr": d, "d_lo": lo, "d_hi": hi,
            "step_sr_micro": float(np.mean([x["step_success"] for x in rows])),
            "ele_acc": float(np.mean([x["element_correct"] for x in rows])),
            "same_action": float(np.mean([by[u]["action"] == ref_by[u]["action"] for u in ref_by])),
            "vis_kept": float(np.mean([x["tok_current_visual"] for x in rows])),
            "prompt_tok": float(np.mean([x["tok_prompt_total"] for x in rows])),
            "prefill_ms": st.median(x["prefill_ms"] for x in rows[warm:]),
            "compression_ms": st.median(x["compression_ms"] for x in rows[warm:]),
            "step_ms": st.median(lat), "path": str(p.relative_to(REPO)),
        })
    order = {m: i for i, m in enumerate(["generic_current", "dedup_overlap_linkaware"] + METHODS)}
    table.sort(key=lambda t: (t["drop_ratio"] if t["method"].startswith("budget_") else -1, order.get(t["method"], 99)))
    pct = lambda v: f"{100 * v:.1f}"
    out += ["## 1. 결과표", "",
            "| 방법 | drop_ratio | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ task 평균 vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | 남은 시각 토큰 | 프롬프트 토큰 | prefill ms | 축소 ms | step ms (중앙값) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['method']} | {t['drop_ratio'] if t['drop_ratio'] is not None else '-'} | "
                   f"{pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['step_sr_se'])} | "
                   + ("-" if t["method"] == "generic_current" else
                      f"{100 * t['d_sr']:+.1f} [{100 * t['d_lo']:+.1f}, {100 * t['d_hi']:+.1f}]")
                   + f" | {pct(t['ele_acc'])} | {pct(t['same_action'])} | {t['vis_kept']:.0f} | {t['prompt_tok']:.0f} | "
                     f"{t['prefill_ms']:.0f} | {t['compression_ms']:.1f} | {t['step_ms']:.0f} |")

    # ours vs each baseline at the same budget
    out += ["", "## 2. 같은 예산에서 ours와 비교 (Step SR 차이, ours − 상대, task paired bootstrap)", "",
            "| drop_ratio | 상대 | Δ [95% CI] |", "|---|---|---|"]
    for r in sorted({t["drop_ratio"] for t in table if t["method"].startswith("budget_")}):
        for ours in ["budget_ours", "budget_ours_linkaware"]:
            a = A.per_task(runs[f"{ours}@drop_ratio={r}"][1], "step_success")
            for other in METHODS:
                if other == ours or (ours == "budget_ours_linkaware" and other == "budget_ours"):
                    continue
                d, lo, hi = A.paired_bootstrap(a, A.per_task(runs[f"{other}@drop_ratio={r}"][1], "step_success"),
                                               bs["resamples"], bs["ci"])
                out.append(f"| {r} | {ours} vs {other} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")

    # link-aware judgment effect on categories
    la = runs["dedup_overlap_linkaware@drop_ratio=1.0"][1]
    tot = sum(x["n_visual_total"] for x in ref_rows)
    c0, c1 = Counter(), Counter()
    for x in ref_rows:
        c0.update(x["cell_counts"])
    for x in la:
        c1.update(x["cell_counts"])
    out += ["", "## 3. 링크 색 처리(link-aware)에 따른 판정 분포 (전체 시각 토큰 대비 %)", "",
            "| 판정 | 기본 | link-aware |", "|---|---|---|"]
    for c in A.CATS:
        out.append(f"| {c} | {100 * c0[c] / tot:.1f} | {100 * c1[c] / tot:.1f} |")

    # page-type breakdown at each budget for ours vs random
    out += ["", "## 4. 페이지 유형별 Step SR (step 평균)", "",
            "| 유형 | step | drop_ratio | ref | ours | ours_linkaware | ssp_like | fastv | random |", "|---|---|---|---|---|---|---|---|---|"]
    types = Counter(x["page_type"] for x in ref_rows)
    for ty in ["body", "form", "table", "image"]:
        uids = {x["action_uid"] for x in ref_rows if x["page_type"] == ty}
        sr = lambda rows: pct(np.mean([x["step_success"] for x in rows if x["action_uid"] in uids]))
        for r in sorted({t["drop_ratio"] for t in table if t["method"].startswith("budget_")}):
            out.append(f"| {ty} | {types[ty]} | {r} | {sr(ref_rows)} | "
                       + " | ".join(sr(runs[f"{m}@drop_ratio={r}"][1]) for m in
                                    ["budget_ours", "budget_ours_linkaware", "budget_ssp_like", "budget_fastv",
                                     "budget_random"]) + " |")

    od = REPO / "results/tables"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(out))


if __name__ == "__main__":
    main()
