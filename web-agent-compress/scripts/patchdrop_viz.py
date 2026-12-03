"""Visualize which screenshot tokens were judged redundant with the DOM (and why others were kept).

For each page type picks the steps with the most / median overlap cells, re-derives the judgment
(must equal the saved npz), and writes
  results/analysis/patchdrop/<page_type>_<k>.png   crop with per-cell category overlay
  results/analysis/patchdrop/examples.json          DOM lines behind dropped / kept-because-truncated cells
"""

from __future__ import annotations

import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from lxml import html as lxml_html
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
Image.MAX_IMAGE_PIXELS = None
import m2w_patchdrop as R  # noqa: E402
import m2w_pilot as P  # noqa: E402
from wac.input import overlap as O  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom"
COLORS = {"overlap": (230, 40, 40), "representative": (40, 90, 230), "visual_signal": (30, 170, 60),
          "always_keep": (150, 60, 200), "visual_mismatch": (0, 170, 170), "text_not_in_dom": (240, 150, 0),
          "background": (120, 120, 120)}


def main(model="qwen3vl_8b", run=0, per_type=2):
    rd = REPO / "results" / BENCH / "generic_current" / model / f"run{run}"
    cfg = json.loads((rd / "run_config.json").read_text())
    a = cfg["args"]
    rows = [json.loads(l) for l in (rd / "steps.jsonl").open()]
    by = defaultdict(list)
    for r in rows:
        by[r["page_type"]].append(r)
    pick = {}
    for ty, xs in by.items():
        xs = sorted(xs, key=lambda r: -r["cell_counts"]["overlap"])
        sel = [xs[0], xs[len(xs) // 2]][:per_type]
        for k, r in enumerate(sel):
            pick[r["action_uid"]] = (ty, k, r)
    params = O.JudgeParams(**cfg["judge_params"])
    bench = P.load_yaml("benchmarks.yaml")
    dev = bench["benchmarks"]["mm_mind2web"]["dev_subset"]
    vp = bench["common"]["viewport"]
    files = P.split_files(dev["split"])
    od = REPO / "results/analysis/patchdrop"
    od.mkdir(parents=True, exist_ok=True)
    examples = []
    for row in P.iter_steps(files, {r["task_id"] for _, _, r in pick.values()}):
        if row["action_uid"] not in pick:
            continue
        ty, k, rec = pick[row["action_uid"]]
        pos = [json.loads(c) for c in row["pos_candidates"]]
        bbox = json.loads(pos[0]["attributes"]).get("bounding_box_rect") if pos else None
        image = P.crop_image(row["screenshot"]["bytes"], bbox, vp["width"], vp["height"], a["crop"])
        full_h = Image.open(io.BytesIO(row["screenshot"]["bytes"])).size[1]
        top = 0
        if a["crop"] == "target" and bbox:
            x, y, w, h = (float(v) for v in bbox.split(","))
            top = int(min(max(y + h / 2 - vp["height"] / 2, 0), max(full_h - vp["height"], 0)))
        tree = lxml_html.fromstring(row["cleaned_html"])
        W, H = image.size
        els, lines = R.viewport_elements(row, tree, top, W, H, a["dom_max_chars"])
        gh, gw = rec["grid_hw"]
        J = O.judge(np.asarray(image), els, gh, gw, params)
        saved = np.load(REPO / rec["obs_snapshot_path"])
        assert np.array_equal(saved["category"].ravel(), J.category), "judgment not reproducible"
        ys, xs = O.cell_edges(gh, H), O.cell_edges(gw, W)
        ov = Image.new("RGBA", image.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        for i in range(gh):
            for j in range(gw):
                c = O.CATEGORIES[J.category[i * gw + j]]
                if c in COLORS:
                    d.rectangle([xs[j], ys[i], xs[j + 1] - 1, ys[i + 1] - 1], fill=COLORS[c] + (90,),
                                outline=COLORS[c] + (160,))
        out = Image.alpha_composite(image.convert("RGBA"), ov).convert("RGB")
        name = f"{ty}_{k}.png"
        out.save(od / name)

        # which DOM elements own the dropped cells / the truncated-text cells
        cat = J.category.reshape(gh, gw)

        def owners(category):
            res = []
            for e in els:
                if not e.is_text_leaf:
                    continue
                x, y, w, h = e.bbox
                i0, i1 = np.searchsorted(ys, max(y, 0), "right") - 1, np.searchsorted(ys, min(y + h, H) - 1, "right")
                j0, j1 = np.searchsorted(xs, max(x, 0), "right") - 1, np.searchsorted(xs, min(x + w, W) - 1, "right")
                n = int((cat[max(i0, 0):i1, max(j0, 0):j1] == O.CATEGORIES.index(category)).sum())
                if n:
                    res.append({"bid": e.bid, "tag": e.tag, "cells": n, "text": e.text[:160]})
            return sorted(res, key=lambda r: -r["cells"])[:8]

        examples.append({
            "image": name, "page_type": ty, "action_uid": row["action_uid"], "website": row["website"],
            "task": row["confirmed_task"], "grid_hw": [gh, gw], "counts": J.counts,
            "n_dom_lines": len(lines), "dom_lines_head": lines[:25],
            "dropped_owners": owners("overlap"), "truncated_owners": owners("text_not_in_dom"),
            "signal_owners": owners("visual_signal"),
            "ref_action": rec["action"], "gold": rec["gold_op"], "ref_correct": rec["element_correct"],
        })
    (od / "examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))
    print(f"wrote {len(examples)} examples to {od}")


if __name__ == "__main__":
    main()
