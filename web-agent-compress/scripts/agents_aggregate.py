"""Aggregate m2w_agents.py -> results/tables/mm_mind2web_dev_vpdom_agents.{md,csv} (steps.jsonl + agents_aux.jsonl)."""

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
BENCH = "mm_mind2web_dev_vpdom_agents"
ORDER = ["generic_current", "random_cand20", "mindact_rank20", "mindact_mc", "seeact_choice", "focus_dom",
         "lcow_selfctx_dom"]
PAIRS = [("mindact_rank20", "random_cand20"), ("focus_dom", "lcow_selfctx_dom"), ("mindact_mc", "seeact_choice")]
OURS = [("mm_mind2web_dev_vpdom_inner", "dom_markup_emb"), ("mm_mind2web_dev_vpdom_text", "text_and_overlap"),
        ("mm_mind2web_dev_vpdom_text", "text_dedup"), ("mm_mind2web_dev_vpdom_budget", "budget_ours@drop_ratio=0.5")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = B.load(BENCH, args.model, args.run)
    aux = [json.loads(l) for l in (REPO / "results" / BENCH / "agents_aux.jsonl").open()]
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
    gold_ids = {x["action_uid"] for x in ref if x["gold_in_candidates"]}
    ax_g = [x for x in aux if x["action_uid"] in gold_ids]
    fg = [k for x in aux for k in x.get("focus_gold_kept", [])]
    lg = [k for x in aux for k in x.get("lcow_gold_kept", [])]
    out = ["# mm_mind2web_dev_vpdom 공개 웹 에이전트 파이프라인 비교 (학습 없음, 같은 세팅)", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step. "
           "모든 LLM 호출은 같은 Qwen3-VL-8B, 후보 50개·crop·viewport DOM 동일",
           "- 출처: MindAct(OSU Mind2Web@33bd95c, ranker osunlp/MindAct_CandidateGeneration_deberta-v3-base@92d3ddcb), "
           "SeeAct(OSU SeeAct@2434627, offline text_choice), FocusAgent(AgentLab PR #302 @9873a71, line retriever 기본값), "
           "LCoW(dgjun32/lcow_iclr2025@9190caa, 학습된 contextualizer 미공개 → 저장소의 self-contextualization 프롬프트)",
           f"- MindAct ranker recall@20(정답이 후보에 있는 {len(ax_g)} step): "
           f"{pct(np.mean([x['ranker_gold_recall'] for x in ax_g]))}%",
           f"- FocusAgent: 답 파싱 성공 {pct(np.mean([x['focus_parse_ok'] for x in aux]))}% (실패 시 전체 DOM, 원 코드 동작), "
           f"남긴 DOM 줄 비율 평균 {pct(np.mean([x['focus_kept_frac'] for x in aux]))}%, 정답 DOM 줄 유지 {pct(np.mean(fg)) if fg else '-'}%",
           f"- LCoW: <extraction> 파싱 성공 {pct(np.mean([x['lcow_parse_ok'] for x in aux]))}%, 정답 bid가 extraction에 남은 비율 "
           f"{pct(np.mean(lg)) if lg else '-'}%",
           "- mindact_mc·seeact_choice는 별도 grounding 호출 없이 방법 자체가 답을 낸다(프롬프트·후보 표현도 원 코드). "
           "나머지는 축소된 관찰을 우리 grounding 프롬프트에 넣는다",
           "- 로그 스키마 검사: " + ("통과" if not problems else "; ".join(problems)),
           f"- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 {same}/{n} step 액션 동일",
           f"- 지연은 첫 {warm} step 제외 중앙값(모든 호출 합), CI는 task 단위 paired bootstrap {bs['resamples']}회", ""]
    ref_sr = A.per_task(ref, "step_success")
    table = []
    for b in ORDER:
        if b not in runs:
            continue
        p, rows = runs[b]
        sr = A.per_task(rows, "step_success")
        m, se = A.mean_se(sr.values())
        d, lo, hi = A.paired_bootstrap(sr, ref_sr, bs["resamples"], bs["ci"]) if b != "generic_current" else (0, 0, 0)
        table.append({"baseline": b, "step_sr_micro": mean(rows, "step_success"), "step_sr": m, "se": se,
                      "d": d, "lo": lo, "hi": hi, "ele_acc": mean(rows, "element_correct"),
                      "op_f1": mean(rows, "op_f1"), "n_calls": mean(rows, "n_llm_calls"),
                      "tok_final": mean(rows, "tok_prompt_total"), "tok_all": mean(rows, "tok_in_all_calls"),
                      "gen_all": mean(rows, "tok_gen_all_calls"),
                      "step_ms": st.median(x["step_total_ms"] for x in rows[warm:]), "path": str(p.relative_to(REPO))})
    out += ["## 1. 결과표", "",
            "| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | Op F1 | LLM 호출 수 | 마지막 호출 입력 토큰 | 모든 호출 입력 토큰 | 모든 호출 생성 토큰 | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['baseline']} | {pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['se'])} | "
                   + ("-" if t["baseline"] == "generic_current" else ci(t["d"], t["lo"], t["hi"]))
                   + f" | {pct(t['ele_acc'])} | {pct(t['op_f1'])} | {t['n_calls']:.1f} | {t['tok_final']:.0f} | "
                     f"{t['tok_all']:.0f} | {t['gen_all']:.0f} | {t['step_ms']:.0f} |")
    out += ["", "## 2. 직접 비교 (Step SR 차이, task paired bootstrap)", "", "| A − B | Δ [95% CI] |", "|---|---|"]
    for a_, b_ in PAIRS:
        if a_ in runs and b_ in runs:
            out.append(f"| {a_} − {b_} | " + ci(*A.paired_bootstrap(A.per_task(runs[a_][1], "step_success"),
                                                                     A.per_task(runs[b_][1], "step_success"),
                                                                     bs["resamples"], bs["ci"])) + " |")
    out += ["", "## 3. 우리 쪽 입력 축소 조건과 비교 (같은 402 step, 같은 기준 재현)", "",
            "| 우리 조건 (result id) | Step SR | 프롬프트 토큰 | step ms | 우리 − focus_dom [95% CI] | 우리 − lcow_selfctx_dom [95% CI] |",
            "|---|---|---|---|---|---|"]
    for bench_, cond in OURS:
        o = B.load(bench_, args.model, args.run).get(cond)
        if not o:
            continue
        rows = o[1]
        cells = []
        for other in ["focus_dom", "lcow_selfctx_dom"]:
            cells.append(ci(*A.paired_bootstrap(A.per_task(rows, "step_success"), A.per_task(runs[other][1], "step_success"),
                                                bs["resamples"], bs["ci"])) if other in runs else "-")
        tok = "n_prompt_after_ops" if "n_prompt_after_ops" in rows[0] else "tok_prompt_total"
        out.append(f"| {cond} ({bench_}) | {pct(mean(rows, 'step_success'))} | {mean(rows, tok):.0f} | "
                   f"{st.median(x['step_total_ms'] for x in rows[warm:]):.0f} | {cells[0]} | {cells[1]} |")
    od = REPO / "results/tables"
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(out))


if __name__ == "__main__":
    main()
