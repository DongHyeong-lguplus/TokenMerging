"""Aggregate mm_mind2web_dev_vpdom patch-drop runs (T12 screenshot part / T13 completion criteria).

Writes results/tables/mm_mind2web_dev_vpdom.{md,csv}. All numbers are computed from steps.jsonl.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
BENCH = "mm_mind2web_dev_vpdom"
CATS = ["always_keep", "visual_mismatch", "visual_signal", "representative", "overlap", "text_not_in_dom",
        "background", "other"]
SEL = ["dedup_overlap", "dedup_random", "dedup_synergy_first", "guipruner_ssp_like", "fastv",
       "drop_stage_layer2", "drop_stage_layer4"]


def schema_fields(proto):
    f = []
    for v in proto["logging"]["step_jsonl"].values():
        f += v
    return f


def load(model, run):
    runs = {}
    for p in sorted((REPO / "results" / BENCH).glob(f"*/{model}/run{run}/steps.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        if rows:
            runs[rows[0]["baseline"]] = (p, rows)
    return runs


def per_task(rows, field):
    by = defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(float(r[field]))
    return {t: float(np.mean(v)) for t, v in by.items()}


def mean_se(xs):
    xs = np.asarray(list(xs), float)
    return xs.mean(), xs.std(ddof=1) / np.sqrt(len(xs))


def paired_bootstrap(a, b, resamples, ci, seed=0):
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (resamples, len(d)))].mean(1)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, (1 + ci) / 2])
    return d.mean(), lo, hi


def split_name(b):
    m = re.match(r"(.+)@drop_ratio=([\d.]+)$", b)
    return (m.group(1), float(m.group(2))) if m else (b, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = load(args.model, args.run)
    ref_rows = runs["generic_current"][1]
    ref_by_uid = {r["action_uid"]: r for r in ref_rows}
    n_steps = len(ref_rows)
    out = []

    # ---------------------------------------------------------- 0. schema / completeness
    fields = schema_fields(proto)
    problems = []
    for b, (p, rows) in runs.items():
        miss = {f for r in rows for f in fields if f not in r}
        if miss:
            problems.append(f"{b}: missing {sorted(miss)}")
        if len(rows) != n_steps:
            problems.append(f"{b}: {len(rows)} steps (ref {n_steps})")
    out += ["# mm_mind2web_dev_vpdom 패치 제거 ablation", "",
            f"- 모델 {args.model}, run{args.run}, HF stateful(SDPA) 백엔드, temperature 0. 조건 {len(runs)}개 × {n_steps} step",
            f"- 로그 스키마 검사(protocol.yaml step_jsonl {len(fields)}개 필드): " + ("통과" if not problems else "; ".join(problems)),
            f"- 지연 통계는 각 run의 첫 {warm} step 제외(warmup_steps)", ""]

    # ---------------------------------------------------------- 1. count matching check
    out += ["## 1. 제거 개수 일치 확인 (dedup_overlap 기준)", "", "| drop_ratio | 조건 | 스텝별 제거 수 불일치 | 평균 제거 시각 토큰 | 시각 토큰 대비 |", "|---|---|---|---|---|"]
    ratios = sorted({split_name(b)[1] for b in runs if split_name(b)[1] is not None})
    for r in ratios:
        base = {x["action_uid"]: x["n_visual_dropped"] for x in runs[f"dedup_overlap@drop_ratio={r}"][1]}
        for s in SEL:
            rows = runs[f"{s}@drop_ratio={r}"][1]
            mism = sum(x["n_visual_dropped"] != base[x["action_uid"]] for x in rows)
            md = np.mean([x["n_visual_dropped"] for x in rows])
            frac = np.mean([x["n_visual_dropped"] / max(x["n_visual_total"], 1) for x in rows])
            out.append(f"| {r} | {s} | {mism} | {md:.1f} | {100 * frac:.1f}% |")
    out.append("")

    # ---------------------------------------------------------- 2. main table
    table = []
    for b, (p, rows) in runs.items():
        base, r = split_name(b)
        rec = {"baseline": b, "method": base, "drop_ratio": r, "n_steps": len(rows)}
        for name, field in [("ele_acc", "element_correct"), ("op_f1", "op_f1"), ("step_sr", "step_success")]:
            rec[name] = float(np.mean([float(x[field]) for x in rows]))
            rec[name + "_macro"], rec[name + "_macro_se"] = mean_se(per_task(rows, field).values())
        rec["same_action_as_ref"] = float(np.mean([x["action"].strip() == ref_by_uid[x["action_uid"]]["action"].strip()
                                                  for x in rows]))
        rec["vis_tok_kept"] = float(np.mean([x["tok_current_visual"] for x in rows]))
        rec["prompt_tok"] = float(np.mean([x["tok_prompt_total"] for x in rows]))
        rec["vis_drop_frac"] = float(np.mean([x["n_visual_dropped"] / x["n_visual_total"] if x["n_visual_total"] else 0
                                              for x in rows]))
        w = rows[warm:]
        rec["prefill_ms_med"] = st.median(x["prefill_ms"] for x in w)
        rec["ttft_ms_med"] = st.median(x["ttft_ms"] for x in w)
        rec["step_ms_med"] = st.median(x["step_total_ms"] for x in w)
        rec["n_reused_ref"] = sum(x["reused_output_of"] == "generic_current" for x in rows)
        if b != "generic_current":
            for name, field in [("ele_acc", "element_correct"), ("step_sr", "step_success")]:
                d, lo, hi = paired_bootstrap(per_task(rows, field), per_task(ref_rows, field), bs["resamples"], bs["ci"])
                rec[f"d_{name}"] = d
                rec[f"d_{name}_ci"] = f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]" + ("" if lo > 0 or hi < 0 else " ~")
        rec["source"] = str(p.relative_to(REPO))
        table.append(rec)
    order = {m: i for i, m in enumerate(["generic_current", "axtree_only"] + SEL)}
    table.sort(key=lambda x: (x["drop_ratio"] or 0, order.get(x["method"], 99)))

    def pct(x):
        return f"{100 * x:.1f}"

    out += ["## 2. 조건별 결과", "",
            "Δ는 generic_current(HF, 제거 없음) 대비 task-macro 차이(%p), paired bootstrap 95% CI. `~`는 CI가 0을 포함.",
            "같은 액션 = generic_current와 출력 문자열이 같은 step 비율(정보 손실의 직접 지표).", "",
            "| 조건 | r | Ele.Acc | Op.F1 | Step SR | ΔEle.Acc [CI] | ΔStep SR [CI] | 같은 액션 | 시각 토큰 | 시각 제거율 | 프롬프트 토큰 | prefill ms | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['method']} | {t['drop_ratio'] if t['drop_ratio'] is not None else '-'} | {pct(t['ele_acc'])} | "
                   f"{pct(t['op_f1'])} | {pct(t['step_sr'])} | {t.get('d_ele_acc_ci', '-')} | {t.get('d_step_sr_ci', '-')} | "
                   f"{pct(t['same_action_as_ref'])} | {t['vis_tok_kept']:.0f} | {pct(t['vis_drop_frac'])}% | "
                   f"{t['prompt_tok']:.0f} | {t['prefill_ms_med']:.0f} | {t['step_ms_med']:.0f} |")
    out.append("")

    # ---------------------------------------------------------- 3. stage comparison
    out += ["## 3. 제거 단계 비교: 임베딩 vs LLM 2·4층 (같은 마스크)", "",
            "| r | 단계 | Ele.Acc | Step SR | ΔStep SR [CI] | 같은 액션 | prefill ms (med) |", "|---|---|---|---|---|---|---|"]
    tb = {t["baseline"]: t for t in table}
    for r in ratios:
        for s, lab in [("dedup_overlap", "embedding"), ("drop_stage_layer2", "layer 2"), ("drop_stage_layer4", "layer 4")]:
            t = tb[f"{s}@drop_ratio={r}"]
            out.append(f"| {r} | {lab} | {pct(t['ele_acc'])} | {pct(t['step_sr'])} | {t['d_step_sr_ci']} | "
                       f"{pct(t['same_action_as_ref'])} | {t['prefill_ms_med']:.0f} |")
    out.append("")

    # ---------------------------------------------------------- 4. page types
    by_type = defaultdict(list)
    for x in ref_rows:
        by_type[x["page_type"]].append(x)
    full = {x["action_uid"]: x for x in runs[f"dedup_overlap@drop_ratio={max(ratios)}"][1]}
    out += ["## 4. 페이지 유형별 셀 판정 비율 (시각 토큰 = 32×32px 병합 패치)", "",
            "| 유형 | step | 평균 시각 토큰 | " + " | ".join(CATS) + f" | Step SR ref → overlap@{max(ratios)} |",
            "|---|---|---|" + "---|" * len(CATS) + "---|"]
    type_rows = []
    for ty in ["body", "form", "table", "image"]:
        xs = by_type.get(ty, [])
        if not xs:
            out.append(f"| {ty} | 0 |" + " - |" * (len(CATS) + 2))
            continue
        tot = sum(x["n_visual_total"] for x in xs)
        c = Counter()
        for x in xs:
            c.update(x["cell_counts"])
        sr0 = np.mean([x["step_success"] for x in xs])
        sr1 = np.mean([full[x["action_uid"]]["step_success"] for x in xs])
        out.append(f"| {ty} | {len(xs)} | {tot / len(xs):.0f} | " + " | ".join(f"{100 * c[k] / tot:.1f}%" for k in CATS)
                   + f" | {pct(sr0)} → {pct(sr1)} |")
        type_rows.append({"page_type": ty, "steps": len(xs), **{k: c[k] / tot for k in CATS}})
    tot = sum(x["n_visual_total"] for x in ref_rows)
    c = Counter()
    for x in ref_rows:
        c.update(x["cell_counts"])
    out.append(f"| 전체 | {len(ref_rows)} | {tot / len(ref_rows):.0f} | " + " | ".join(f"{100 * c[k] / tot:.1f}%" for k in CATS) + " | |")
    out.append("")

    # ---------------------------------------------------------- 5. encoder share
    w = ref_rows[warm:]
    share = [x["encoder_ms"] / x["step_total_ms"] for x in w]
    enc = [x["encoder_ms"] for x in w]
    comp = [x["judge_ms"] for x in w]
    out += ["## 5. 지연 구성 (generic_current, warmup 제외)", "",
            f"- encoder_ms 중앙값 {st.median(enc):.0f} ms, step_total_ms 중앙값 {st.median(x['step_total_ms'] for x in w):.0f} ms",
            f"- encoder_ms / step_total_ms: 중앙값 {100 * st.median(share):.1f}%, 평균 {100 * np.mean(share):.1f}%",
            f"- overlap 판정(compression_ms, CPU) 중앙값 {st.median(comp):.1f} ms",
            f"- prefill_ms 중앙값 {st.median(x['prefill_ms'] for x in w):.0f}, decode_ms 중앙값 {st.median(x['decode_ms'] for x in w):.0f}",
            ""]
    out += ["원본 로그: `results/" + BENCH + "/<조건>/" + args.model + f"/run{args.run}/steps.jsonl`, 셀 판정: `results/{BENCH}/_judgments/run{args.run}/*.npz`"]

    od = REPO / "results/tables"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    cols = list(dict.fromkeys(k for t in table for k in t))
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(table)
    with (od / f"{BENCH}_page_types.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(type_rows[0]))
        wr.writeheader()
        wr.writerows(type_rows)
    print("\n".join(out))


if __name__ == "__main__":
    main()
