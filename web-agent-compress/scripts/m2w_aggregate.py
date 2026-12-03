"""Aggregate mm_mind2web_dev pilot runs into a Markdown + CSV table (pilot until T9 exists).

Usage: python scripts/m2w_aggregate.py --ref generic_current
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BENCH = "mm_mind2web_dev"


def load_runs():
    runs = {}
    for f in sorted((REPO / "results" / BENCH).glob("*/*/run*/steps.jsonl")):
        rows = [json.loads(l) for l in f.open()]
        key = f"{rows[0]['baseline']}/{rows[0]['model']}/run{rows[0]['run_idx']}"
        runs[key] = (f, rows)
    return runs


def mean_se(xs):
    m = sum(xs) / len(xs)
    se = st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return m, se


def per_task(rows, field):
    by = defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(float(r[field]))
    return {t: sum(v) / len(v) for t, v in by.items()}


def task_success(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(r["step_success"])
    return {t: float(all(v)) for t, v in by.items()}


def paired_bootstrap(a: dict, b: dict, resamples: int, ci: float, seed: int = 0):
    """Bootstrap over tasks of mean(a - b) on the shared task set."""
    keys = sorted(set(a) & set(b))
    diffs = [a[k] - b[k] for k in keys]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(resamples))
    lo = boots[int((1 - ci) / 2 * resamples)]
    hi = boots[int((1 + ci) / 2 * resamples) - 1]
    return sum(diffs) / len(diffs), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="generic_current")
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs = proto["stats"]["bootstrap"]
    warm = proto["latency"]["warmup_steps"]

    runs = load_runs()
    out_dir = REPO / "results/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = []
    ref_key = next((k for k in runs if k.startswith(args.ref + "/")), None)
    for key, (path, rows) in runs.items():
        ok = [r for r in rows if r["error"] is None]
        lat = [r["step_total_ms"] for r in rows[warm:]]
        ttft = [r["ttft_ms"] for r in rows[warm:] if r["ttft_ms"] is not None]
        rec = {"run": key, "n_tasks": len({r["task_id"] for r in rows}), "n_steps": len(rows),
               "n_errors": len(rows) - len(ok),
               "n_invalid": sum(not r["action_valid"] for r in rows)}
        for name, field in [("ele_acc", "element_correct"), ("op_f1", "op_f1"), ("step_sr", "step_success")]:
            rec[f"{name}_micro"] = sum(float(r[field]) for r in rows) / len(rows)
            m, se = mean_se(list(per_task(rows, field).values()))
            rec[f"{name}_macro"], rec[f"{name}_macro_se"] = m, se
        m, se = mean_se(list(task_success(rows).values()))
        rec["task_sr"], rec["task_sr_se"] = m, se
        rec["prompt_tok_mean"] = st.mean(r["tok_prompt_total"] for r in ok)
        rec["gen_tok_mean"] = st.mean(r["tok_generated"] for r in ok)
        rec["ttft_ms_median"] = st.median(ttft)
        rec["step_ms_median"] = st.median(lat)
        rec["source"] = str(path.relative_to(REPO))
        if ref_key and key != ref_key:
            ref_rows = runs[ref_key][1]
            for name, field in [("ele_acc", "element_correct"), ("step_sr", "step_success")]:
                d, lo, hi = paired_bootstrap(per_task(rows, field), per_task(ref_rows, field),
                                             bs["resamples"], bs["ci"])
                rec[f"d_{name}_vs_ref"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" 차이 불명확" if lo <= 0 <= hi else "")
            ref_tok = {r["action_uid"]: r["tok_prompt_total"] for r in ref_rows if r["tok_prompt_total"]}
            diffs = [ref_tok[r["action_uid"]] - r["tok_prompt_total"] for r in ok if r["action_uid"] in ref_tok]
            if diffs:
                rec["ref_minus_this_prompt_tok_median"] = st.median(diffs)
        table.append(rec)

    cols = sorted({k for r in table for k in r}, key=lambda c: list(table[0]).index(c) if c in table[0] else 99)
    with (out_dir / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)

    def pct(x):
        return f"{100 * x:.1f}"

    lines = [f"# {BENCH} pilot (ref={args.ref})", "",
             "| run | tasks/steps | Ele.Acc (step) | Op.F1 (step) | Step SR (step) | Step SR (task-macro ± SE) | Task SR ± SE | prompt tok | TTFT ms (med) | step ms (med) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        lines.append(
            f"| {r['run']} | {r['n_tasks']}/{r['n_steps']} | {pct(r['ele_acc_micro'])} | {pct(r['op_f1_micro'])} | "
            f"{pct(r['step_sr_micro'])} | {pct(r['step_sr_macro'])} ± {pct(r['step_sr_macro_se'])} | "
            f"{pct(r['task_sr'])} ± {pct(r['task_sr_se'])} | {r['prompt_tok_mean']:.0f} | "
            f"{r['ttft_ms_median']:.0f} | {r['step_ms_median']:.0f} |")
    for r in table:
        if "d_ele_acc_vs_ref" in r:
            lines += ["", f"- {r['run']} − {args.ref} (task-macro, paired bootstrap {bs['ci']:.0%} CI, {bs['resamples']} resamples): "
                      f"Ele.Acc {r['d_ele_acc_vs_ref']}, Step SR {r['d_step_sr_vs_ref']}; "
                      f"프롬프트 토큰 차이 중앙값 {r.get('ref_minus_this_prompt_tok_median')}"]
    lines += ["", "원본 로그: " + ", ".join(r["source"] for r in table)]
    (out_dir / f"{BENCH}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
