"""Analyse the progressive (layer-wise) image+DOM dropping run (m2w_progressive.py).

Writes
  results/tables/mm_mind2web_dev_vpdom_prog.md / .csv        accuracy + per-layer survival tables
  results/analysis/progressive/<page_type>_<cond>.png         alive image cells per stage
  results/analysis/progressive/examples.md                    task/query + surviving DOM lines per stage
All numbers are computed from steps.jsonl and the saved per-step npz files.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
Image.MAX_IMAGE_PIXELS = None

import patchdrop_aggregate as A  # noqa: E402
import patchdrop_budget_aggregate as B  # noqa: E402
from wac.input import overlap as O  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_prog"
WORD = re.compile(r"[a-z0-9]{3,}")
STOP = {"the", "and", "for", "with", "from", "that", "this", "your", "you", "are", "all", "any", "into", "find"}


def words(s):
    return {w for w in WORD.findall(s.lower()) if w not in STOP}


def gold_cells(gbox, gh, gw, H, W):
    if not gbox:
        return np.array([], np.int64)
    ys, xs = O.cell_edges(gh, H), O.cell_edges(gw, W)
    x, y, w, h = gbox
    ix = np.clip(np.minimum(xs[1:], x + w) - np.maximum(xs[:-1], x), 0, None) > 0
    iy = np.clip(np.minimum(ys[1:], y + h) - np.maximum(ys[:-1], y), 0, None) > 0
    return np.flatnonzero(np.outer(iy, ix).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--examples", type=int, default=1, help="example steps per page type")
    args = ap.parse_args()
    proto = yaml.safe_load((REPO / "configs/protocol.yaml").read_text())
    bs, warm = proto["stats"]["bootstrap"], proto["latency"]["warmup_steps"]
    runs = B.load(BENCH, args.model, args.run)
    ref = runs["generic_current"][1]
    ref_by = {r["action_uid"]: r for r in ref}
    n = len(ref)
    cfg = json.loads((runs["generic_current"][0].parent / "run_config.json").read_text())
    schedules = cfg["schedules"]
    H, W = cfg["viewport"]["height"], cfg["viewport"]["width"]
    fields = A.schema_fields(proto)
    problems = [f"{b}: missing {sorted(m)}" for b, (_, rows) in runs.items()
                if (m := {f for r in rows for f in fields if f not in r})]
    problems += [f"{b}: {len(rows)} steps" for b, (_, rows) in runs.items() if len(rows) != n]
    old = B.load("mm_mind2web_dev_vpdom", args.model, args.run)["generic_current"][1]
    same = sum(o["action"] == ref_by[o["action_uid"]]["action"] for o in old if o["action_uid"] in ref_by)
    mean = lambda rows, f: float(np.mean([x[f] for x in rows]))

    out = ["# mm_mind2web_dev_vpdom 층별 점진 제거 (이미지 + viewport DOM, 쿼리 쪽 보존)", "",
           f"- 모델 {args.model}, run{args.run}, HF 백엔드, temperature 0. 조건 {len(runs)}개 × {n} step",
           "- 쿼리 쪽(항상 남김): 시스템, 과제, 이전 액션, 후보 목록, 질문·템플릿, 보호 DOM 줄의 `[bid] <tag attrs>` 머리. "
           "제거 대상: 이미지 토큰(group 0), viewport DOM 토큰(group 1)",
           "- 일정(층 L 직전에 남기는 제거 대상 비율, 누적): " + "; ".join(
               f"`{k}` " + ", ".join(f"L{L}:{f}" for L, f in v) for k, v in schedules.items()),
           "- 점수: last = 층 L-1에서 마지막 프롬프트 토큰의 attention(FastV), tail = 질문 꼬리(\"What is the next action?\" + 템플릿) "
           "토큰들의 평균 attention, random = 무작위. pool: joint = 이미지·DOM을 한 순위로(모델이 모달리티를 고름), group = 모달리티별 같은 비율",
           "- 과제 문장은 DOM보다 앞에 있어 causal attention으로 DOM을 볼 수 없으므로 점수의 query로 쓰지 않음",
           "- 로그 스키마 검사: " + ("통과" if not problems else "; ".join(problems)),
           f"- 기준 재현성: `mm_mind2web_dev_vpdom` generic_current와 {same}/{n} step 액션 동일",
           f"- 토큰 구성(step 평균): 전체 {mean(ref, 'tok_prompt_total'):.0f}, 쿼리 쪽 {mean(ref, 'n_query_side'):.0f}, "
           f"이미지 {mean(ref, 'n_prunable_image'):.0f}, DOM(제거 대상) {mean(ref, 'n_prunable_dom'):.0f}",
           f"- 지연은 첫 {warm} step 제외 중앙값. CI는 task 단위 paired bootstrap {bs['resamples']}회", ""]

    ref_sr = A.per_task(ref, "step_success")
    table = []
    for b, (p, rows) in sorted(runs.items(), key=lambda kv: (kv[0] != "generic_current", kv[0])):
        by = {x["action_uid"]: x for x in rows}
        sr = A.per_task(rows, "step_success")
        m, se = A.mean_se(sr.values())
        d, lo, hi = A.paired_bootstrap(sr, ref_sr, bs["resamples"], bs["ci"]) if b != "generic_current" else (0, 0, 0)
        table.append({"baseline": b, "step_sr_micro": mean(rows, "step_success"), "step_sr": m, "se": se,
                      "d": d, "lo": lo, "hi": hi, "ele_acc": mean(rows, "element_correct"),
                      "same_action": float(np.mean([by[u]["action"] == ref_by[u]["action"] for u in ref_by])),
                      "kept_img": mean(rows, "kept_image_last"), "kept_dom": mean(rows, "kept_dom_last"),
                      "prefill_ms": st.median(x["prefill_ms"] for x in rows[warm:]),
                      "step_ms": st.median(x["step_total_ms"] for x in rows[warm:]), "path": str(p.relative_to(REPO))})
    pct = lambda v: f"{100 * v:.1f}"
    out += ["## 1. 정확도·지연", "",
            "| 조건 | Step SR (step 평균) | Step SR (task 평균) ± SE | Δ vs ref [95% CI] | Ele.Acc | ref와 같은 액션 | 마지막 단계 남은 이미지 | 남은 DOM | prefill ms | step ms |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        out.append(f"| {t['baseline']} | {pct(t['step_sr_micro'])} | {pct(t['step_sr'])} ± {pct(t['se'])} | "
                   + ("-" if t["baseline"] == "generic_current" else f"{100 * t['d']:+.1f} [{100 * t['lo']:+.1f}, {100 * t['hi']:+.1f}]")
                   + f" | {pct(t['ele_acc'])} | {pct(t['same_action'])} | {t['kept_img']:.0f} | {t['kept_dom']:.0f} | "
                     f"{t['prefill_ms']:.0f} | {t['step_ms']:.0f} |")
    out += ["", "같은 일정 안에서 점수 방식 비교 (Step SR 차이, task paired bootstrap)", "", "| A − B | Δ [95% CI] |", "|---|---|"]
    for sn in schedules:
        for a_, b_ in [("tail_group", "random_group"), ("last_group", "random_group"), ("tail_joint", "tail_group"),
                       ("last_joint", "last_group"), ("tail_group", "last_group")]:
            ka, kb = f"prog_{sn}_{a_}", f"prog_{sn}_{b_}"
            d, lo, hi = A.paired_bootstrap(A.per_task(runs[ka][1], "step_success"),
                                           A.per_task(runs[kb][1], "step_success"), bs["resamples"], bs["ci"])
            out.append(f"| {ka} − {kb} | {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")

    # ------------------------------------------------------------ per-layer survival from npz
    conds = [b for b in runs if b != "generic_current"]
    # acc[cond][stage][key] = [alive, total]
    acc = {c: defaultdict(lambda: defaultdict(lambda: [0, 0])) for c in conds}
    npz_dir = REPO / ref[0]["obs_snapshot_path"].rsplit("/", 1)[0]
    per_type = defaultdict(list)
    for r in ref:
        z = np.load(REPO / r["obs_snapshot_path"])
        meta = json.loads(str(z["meta"]))
        group, line_of, cat = z["group"], z["line_of"], z["category"]
        gh, gw = (int(v) for v in z["grid_hw"])
        img_idx = np.flatnonzero(group == 0)            # prunable order == visual order for images
        dom_idx = np.flatnonzero(group == 1)
        gcells = set(gold_cells(meta["gold_bbox"], gh, gw, H, W).tolist())
        tw = words(meta["task"] + " " + " ".join(meta["prev"]))
        red = set(meta["line_redundant"])
        line_kind = {}
        for li, s in enumerate(meta["dom_lines"]):
            k = []
            k.append("gold" if meta["line_gold"][li] else None)
            k.append("redundant" if li in red else ("protected" if meta["line_protected"][li] else "other_text"))
            k.append("task_word" if words(s) & tw else "no_task_word")
            line_kind[li] = [x for x in k if x]
        per_type[meta["page_type"]].append(r["action_uid"])
        for c in conds:
            al = z[f"alive__{c}"]
            for si in range(al.shape[0]):
                a = al[si]
                d_ = acc[c][si]
                ai, ad = a[img_idx], a[dom_idx]
                d_["image"][0] += int(ai.sum()); d_["image"][1] += len(ai)
                d_["dom"][0] += int(ad.sum()); d_["dom"][1] += len(ad)
                for ci, cname in enumerate(O.CATEGORIES):
                    m = cat == ci
                    d_[f"img:{cname}"][0] += int(ai[m].sum()); d_[f"img:{cname}"][1] += int(m.sum())
                g = np.array(sorted(gcells), np.int64)
                if len(g):
                    d_["img:gold_cells"][0] += int(ai[g].sum()); d_["img:gold_cells"][1] += len(g)
                lo_ = line_of[dom_idx]
                for li, kinds in line_kind.items():
                    m = lo_ == li
                    if not m.any():
                        continue
                    for k in kinds:
                        d_[f"dom:{k}"][0] += int(ad[m].sum()); d_[f"dom:{k}"][1] += int(m.sum())

    def rate(d_, k):
        a, t = d_[k]
        return f"{100 * a / t:.1f}" if t else "-"

    for sn, sched in schedules.items():
        cs = [f"prog_{sn}_{sc}_{po}" for sc, po in cfg["variants"]]
        out += ["", f"## 2. 층별 생존율 — 일정 `{sn}` (각 단계 직후 남은 비율 %)", "",
                "### 2a. 모달리티 (joint는 모델이 고른 결과, group은 비율 고정이라 같음)", "",
                "| 조건 | " + " | ".join(f"L{L} 이미지 | L{L} DOM" for L, _ in sched) + " |",
                "|---|" + "---|---|" * len(sched)]
        for c in cs:
            out.append(f"| {c} | " + " | ".join(f"{rate(acc[c][si], 'image')} | {rate(acc[c][si], 'dom')}"
                                                for si in range(len(sched))) + " |")
        keys_img = ["img:gold_cells"] + [f"img:{x}" for x in O.CATEGORIES]
        keys_dom = ["dom:gold", "dom:task_word", "dom:no_task_word", "dom:redundant", "dom:protected", "dom:other_text"]
        for title, keys in [("2b. 이미지 칸: 중복 판정 범주·정답 element 칸별", keys_img),
                            ("2c. DOM 토큰: 줄 종류별 (gold=정답 element 줄, task_word=과제·이전 액션 단어 포함, "
                             "redundant=스크린샷과 중복 판정, protected=interactive·후보 줄의 텍스트)", keys_dom)]:
            out += ["", f"### {title}", "", "| 조건 | 단계 | " + " | ".join(k.split(":")[1] for k in keys) + " |",
                    "|---|---|" + "---|" * len(keys)]
            for c in cs:
                if c.endswith("random_group"):
                    continue
                for si, (L, f) in enumerate(sched):
                    out.append(f"| {c} | L{L} ({f}) | " + " | ".join(rate(acc[c][si], k) for k in keys) + " |")

    od = REPO / "results/tables"
    (od / f"{BENCH}.md").write_text("\n".join(out) + "\n")
    with (od / f"{BENCH}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("\n".join(out))
    examples(runs, ref, per_type, schedules, cfg, args)


def examples(runs, ref, per_type, schedules, cfg, args):
    """Per page type: the step with a correct reference and most DOM lines; draw alive cells per stage and
    list surviving DOM lines together with the task/query."""
    import m2w_pilot as P
    import m2w_progressive as G
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.load_yaml("models.yaml")["models"][args.model]["hf_id"])
    offs = G.ByteOffsets(tok)

    def kept_text(line, protected, alive_mask):
        """Re-tokenize the line alone; if the prunable token count matches the in-context count, render
        kept tokens and mark dropped runs with '…'."""
        ids = tok(line + "\n", add_special_tokens=False)["input_ids"]
        full, st_, en_ = offs(ids)
        cut = full.index(b">") + 1 if protected else 0
        pr_ = [i for i in range(len(ids)) if st_[i] >= cut]
        if len(pr_) != len(alive_mask):
            return None
        out, prev_drop = [full[:cut].decode("utf-8", "replace")] if cut else [], False
        for i, a in zip(pr_, alive_mask):
            if a:
                out.append(full[st_[i]:en_[i]].decode("utf-8", "replace"))
                prev_drop = False
            elif not prev_drop:
                out.append("…")
                prev_drop = True
        return "".join(out).replace("\n", " ").replace("|", "/").strip()

    ad = REPO / "results/analysis/progressive"
    ad.mkdir(parents=True, exist_ok=True)
    ref_by = {r["action_uid"]: r for r in ref}
    pick = {}
    for ty, uids in per_type.items():
        good = [u for u in uids if ref_by[u]["step_success"]]
        good.sort(key=lambda u: -ref_by[u]["n_prunable_dom"])
        for u in good[: args.examples]:
            pick[u] = ty
    vp = cfg["viewport"]
    dev = cfg["dev_subset"]
    show = [c for c in [f"prog_{sn}_tail_joint" for sn in schedules] + [f"prog_{sn}_last_joint" for sn in schedules]
            if c in runs]
    md = ["# 층별 점진 제거 예시 (쿼리와 함께 보기)", "",
          "각 예시: 과제·이전 액션(쿼리) → 단계별로 남은 이미지 칸(그림, 밝은 칸이 남은 토큰, 노란 테두리 = 정답 element) "
          "→ 단계별로 남은 DOM 줄(줄 토큰 중 남은 비율). 표시: ★ 정답 element 줄, R 스크린샷과 중복 판정, P 보호 줄", ""]
    files = P.split_files(dev["split"])
    for row in P.iter_steps(files, {ref_by[u]["task_id"] for u in pick}):
        u = row["action_uid"]
        if u not in pick:
            continue
        r = ref_by[u]
        z = np.load(REPO / r["obs_snapshot_path"])
        meta = json.loads(str(z["meta"]))
        top = int(z["top"])
        im = Image.open(io.BytesIO(row["screenshot"]["bytes"])).convert("RGB")
        im = im.crop((0, top, min(im.size[0], vp["width"]), min(im.size[1], top + vp["height"])))
        Wc, Hc = im.size
        gh, gw = (int(v) for v in z["grid_hw"])
        ys, xs = O.cell_edges(gh, Hc), O.cell_edges(gw, Wc)
        group, line_of = z["group"], z["line_of"]
        img_idx, dom_idx = np.flatnonzero(group == 0), np.flatnonzero(group == 1)
        ty = pick[u]
        md += [f"## {ty}: {meta['website']} (`{u}`)", "", f"- **과제(query)**: {meta['task']}",
               f"- **이전 액션**: {' / '.join(meta['prev']) if meta['prev'] else '없음'}",
               f"- **정답**: {meta['gold_op']} → 기준 출력 `{r['action'].strip()[:120]}`", ""]
        for c in show:
            al = z[f"alive__{c}"]
            sn = c.split("_")[1]
            sched = schedules[sn]
            panels = []
            for si in range(al.shape[0]):
                a = al[si][img_idx]
                ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
                d = ImageDraw.Draw(ov)
                for k in range(gh * gw):
                    if not a[k]:
                        i, j = divmod(k, gw)
                        d.rectangle([xs[j], ys[i], xs[j + 1] - 1, ys[i + 1] - 1], fill=(0, 0, 0, 170))
                if meta["gold_bbox"]:
                    x, y, w, h = meta["gold_bbox"]
                    d.rectangle([x, y, x + w, y + h], outline=(255, 220, 0, 255), width=4)
                pn = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
                ImageDraw.Draw(pn).text((8, 8), f"{c} L{sched[si][0]} keep {sched[si][1]}", fill=(255, 0, 0))
                panels.append(pn.resize((Wc // 2, Hc // 2)))
            sheet = Image.new("RGB", (sum(p.size[0] for p in panels), panels[0].size[1]), "white")
            x0 = 0
            for p_ in panels:
                sheet.paste(p_, (x0, 0))
                x0 += p_.size[0]
            name = f"{ty}_{c}.png"
            sheet.save(ad / name)
            run = next(x for x in runs[c][1] if x["action_uid"] == u)
            md += [f"### {c} → 출력 `{run['action'].strip()[:100]}` ({'정답' if run['step_success'] else '오답'})", "",
                   f"![{name}]({name})", "",
                   "| DOM 줄 | " + " | ".join(f"L{L}" for L, _ in sched) + f" | L{sched[-1][0]}에서 남은 토큰 |",
                "|---|" + "---|" * len(sched) + "---|"]
            lo_ = line_of[dom_idx]
            red = set(meta["line_redundant"])
            rows_ = []
            for li, s in enumerate(meta["dom_lines"]):
                m = lo_ == li
                if not m.any():
                    continue
                fr = [float(al[si][dom_idx][m].mean()) for si in range(al.shape[0])]
                mark = ("★" if meta["line_gold"][li] else "") + ("R" if li in red else "") + \
                       ("P" if meta["line_protected"][li] else "")
                kt = kept_text(s, meta["line_protected"][li], al[-1][dom_idx][m])
                rows_.append((fr[-1], fr[0], mark, s, fr, kt))
            rows_.sort(key=lambda x: (-x[0], -x[1]))
            gold_rows = [x for x in rows_ if "★" in x[2]]
            for x in rows_[:12] + [g for g in gold_rows if g not in rows_[:12]]:
                text = x[3].replace("|", "/")[:110]
                md.append(f"| {x[2]} {text} | " + " | ".join(f"{100 * v:.0f}%" for v in x[4])
                          + f" | {(x[5] or '(토큰 경계 불일치)')[:110]} |")
            md.append(f"| (그 외 {max(len(rows_) - 12, 0)}줄 생략) | " + " | ".join("" for _ in sched) + " | |")
            md.append("")
    (ad / "examples.md").write_text("\n".join(md) + "\n")
    print(f"wrote {ad}/examples.md")


if __name__ == "__main__":
    main()
