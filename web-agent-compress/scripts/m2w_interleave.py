"""MM-Mind2Web dev_subset: interleave screenshot patches INTO the serialized DOM (each element's patches
right after its DOM line) instead of one image block before the text. Result id:
`mm_mind2web_dev_vpdom_interleave`.

The vision encoder runs once on the full crop (patch features keep their global ViT context). Each merged
patch cell is assigned to the smallest DOM-line element whose bbox contains the cell centre; the cells of
one element form a "mini image" placed after its line as <|vision_start|> cells <|vision_end|>.
M-RoPE follows Qwen3-VL get_rope_index for an image group: start = current text position,
cell (i, j) -> (start, start + i - i0, start + j - j0) over the group's bounding rectangle, and text
resumes at start + max(rect_h, rect_w). Cells owned by no DOM line ("residual") stay in an image block
at the original place, with their positions on the full grid.

Conditions (same prompt text as `mm_mind2web_dev_vpdom`):
  generic_current     reference: one image block first (built by the same manual path; asserted equal
                      to the processor's input_ids / position_ids on every step)
  interleave          residual block first + element cells after their DOM lines (all 880 cells, once)
  interleave_only     element cells after their DOM lines, residual cells dropped
  block_same_cells    control for interleave_only: the same kept cells, but as one image block first
  interleave_crop     like interleave, but each element's cells are encoded from its own crop at the
                      input stage (crop resized to exactly rect_h x rect_w cells of 32 px, processor min
                      size lowered so small crops are not upscaled); residual cells from the full image
  interleave_crop_only  like interleave_only with crop-encoded element cells
Token counts per condition are identical between the scatter and crop variants.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lxml import html as lxml_html
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
Image.MAX_IMAGE_PIXELS = None

import m2w_patchdrop as R  # noqa: E402
import m2w_pilot as P  # noqa: E402
from wac.backends.qwen3vl_prune import Encoded, Qwen3VLPruner  # noqa: E402
from wac.input import overlap as O  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_interleave"
SRC = REPO / "results/mm_mind2web_dev_vpdom/generic_current/{model}/run{run}/run_config.json"
CONDS = ["generic_current", "interleave", "interleave_only", "block_same_cells", "interleave_crop",
         "interleave_crop_only"]


def crop_features(pr, image, line_groups, gh, gw, feat, ds):
    """Encode each element's cell rectangle as its own image; return per-cell feature tables (Nv, D) where
    element cells come from their crop and all other cells keep the full-image features, plus encoder ms."""
    W, H = image.size
    ys, xs = O.cell_edges(gh, H), O.cell_edges(gw, W)
    ip = pr.processor.image_processor
    merge, patch = pr.merge, ip.patch_size
    unit = merge * patch                                     # 32 px per merged cell
    crops, rects = [], []
    for li, cells in line_groups.items():
        i, j = cells // gw, cells % gw
        i0, i1, j0, j1 = i.min(), i.max() + 1, j.min(), j.max() + 1
        im = image.crop((int(xs[j0]), int(ys[i0]), int(xs[j1]), int(ys[i1])))
        crops.append(im.resize(((j1 - j0) * unit, (i1 - i0) * unit), Image.BICUBIC))
        rects.append((li, i0, j0, i1 - i0, j1 - j0))
    out_f, out_d = feat.clone(), [d.clone() for d in ds]
    if not crops:
        return out_f, out_d, 0.0
    px = ip(images=crops, size={"shortest_edge": unit * unit, "longest_edge": ip.size["longest_edge"]},
            return_tensors="pt")
    grid = px["image_grid_thw"].to(pr.device)
    assert all(int(g[1]) == 2 * r[3] and int(g[2]) == 2 * r[4] for g, r in zip(grid, rects)), "crop grid mismatch"
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.inference_mode():
        o = pr.model.model.get_image_features(px["pixel_values"].to(pr.device), grid, return_dict=True)
    torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
    dsl = [[x.to(feat.dtype) for x in layer] for layer in o.deepstack_features]
    for k, ((li, i0, j0, rh, rw), f) in enumerate(zip(rects, o.pooler_output)):
        cells = line_groups[li]
        local = torch.as_tensor((cells // gw - i0) * rw + (cells % gw - j0), device=pr.device)
        c = torch.as_tensor(cells, device=pr.device)
        out_f[c] = f.to(feat.dtype)[local]
        for L in range(len(out_d)):
            out_d[L][c] = dsl[L][k][local]
    return out_f, out_d, ms
VS, VE, PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"


def assign_cells(owners, gh, gw, H, W):
    """cell -> index of the smallest DOM-line element whose bbox contains the cell centre (-1 = none)."""
    ys, xs = O.cell_edges(gh, H), O.cell_edges(gw, W)
    cy, cx = (ys[:-1] + ys[1:]) / 2, (xs[:-1] + xs[1:]) / 2
    owner = np.full((gh, gw), -1, np.int64)
    best = np.full((gh, gw), np.inf)
    for k, e in enumerate(owners):
        x, y, w, h = e.bbox
        inside = np.outer((cy >= y) & (cy < y + h), (cx >= x) & (cx < x + w))
        better = inside & (w * h < best)
        owner[better], best[better] = k, w * h
    return owner.ravel()


def build(pr, row, descs, dom_lines, image, cell_feat, ds, gh, gw, top_cells, line_groups):
    """Manual Encoded. top_cells: flat cell ids for the leading image block (None = no block);
    line_groups: {line index: flat cell ids} placed after that line."""
    lines = []
    for li, s in enumerate(dom_lines):
        g = line_groups.get(li)
        lines.append(s if g is None or not len(g) else f"{s} {VS}{PAD * len(g)}{VE}")
    msgs = R.build_messages(row, descs, lines, image if top_cells is not None else None)
    text = pr.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if top_cells is not None:
        one = f"{VS}{PAD}{VE}"
        k = text.find(one)
        assert 0 <= k < text.find("Task: "), "leading image placeholder not found before the text"
        text = text[:k] + (f"{VS}{PAD * len(top_cells)}{VE}" if len(top_cells) else "") + text[k + len(one):]
    tok = pr.processor.tokenizer
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(pr.device)
    pad_id = tok.convert_tokens_to_ids(PAD)
    is_pad = (ids[0] == pad_id).cpu().numpy()
    # cell order = order of pad tokens in the sequence
    groups = ([("full", np.asarray(top_cells))] if top_cells is not None and len(top_cells) else []) + \
             [("rect", np.asarray(line_groups[li])) for li in sorted(line_groups) if len(line_groups[li])]
    order = np.concatenate([g for _, g in groups]) if groups else np.zeros(0, np.int64)
    assert is_pad.sum() == len(order), (is_pad.sum(), len(order))
    S = ids.shape[1]
    pos = np.zeros((3, S), np.int64)
    cur, t, gi = 0, 0, 0
    while t < S:
        if not is_pad[t]:
            pos[:, t] = cur
            cur += 1
            t += 1
            continue
        kind, cells = groups[gi]
        i, j = cells // gw, cells % gw
        if kind == "full":                       # positions on the full grid (as the processor does)
            i0, j0, rh, rw = 0, 0, gh, gw
        else:                                    # bounding rectangle of the element's cells
            i0, j0 = i.min(), j.min()
            rh, rw = i.max() - i0 + 1, j.max() - j0 + 1
        n = len(cells)
        pos[0, t:t + n] = cur
        pos[1, t:t + n] = cur + i - i0
        pos[2, t:t + n] = cur + j - j0
        cur += max(rh, rw)
        t += n
        gi += 1
    emb = pr.model.model.get_input_embeddings()(ids)
    vis_pos = torch.as_tensor(np.flatnonzero(is_pad), device=pr.device)
    o = torch.as_tensor(order, device=pr.device)
    if len(order):
        emb[0, vis_pos] = cell_feat[o]
    return Encoded(ids, emb, torch.as_tensor(pos, device=pr.device).view(3, 1, S), vis_pos,
                   [d[o] for d in ds] if len(order) else [], None, (gh, gw), 0.0), order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit-steps", type=int, default=None)
    ap.add_argument("--out-root", default=str(REPO / "results"))
    args = ap.parse_args()
    bench = P.load_yaml("benchmarks.yaml")
    bl = P.load_yaml("baselines.yaml")
    models = P.load_yaml("models.yaml")["models"]
    proto = P.load_yaml("protocol.yaml")
    model_id = args.model or bl["defaults"]["model"]
    src_cfg = json.loads(Path(str(SRC).format(model=model_id, run=args.run)).read_text())
    a = src_cfg["args"]
    dev = bench["benchmarks"]["mm_mind2web"]["dev_subset"]
    vp = bench["common"]["viewport"]
    dec = proto["decoding"]

    def run_dir(b):
        return Path(args.out_root) / proto["logging"]["dir"].removeprefix("results/").format(
            benchmark=BENCH, baseline=b, model=model_id, run_idx=args.run)

    for b in CONDS:
        if run_dir(b).exists() and any(run_dir(b).iterdir()):
            raise SystemExit(f"{run_dir(b)} exists; refusing to overwrite")
    files = P.split_files(dev["split"])
    tasks = P.sample_tasks(files, dev["n_tasks"], dev["sample_seed"])
    assert tasks == src_cfg["tasks"]
    pr = Qwen3VLPruner(models[model_id]["hf_id"])
    hw = {"gpu_model": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "source_args": a, "model_snapshot": os.environ.get("MODEL_REV"), "dev_subset": dev,
           "viewport": vp, "decoding": dec, "hardware": hw, "tasks": tasks,
           "cell_assignment": "smallest DOM-line element bbox containing the cell centre"}
    writers = {}
    for b in CONDS:
        run_dir(b).mkdir(parents=True, exist_ok=True)
        (run_dir(b) / "run_config.json").write_text(json.dumps({**cfg, "baseline": b}, indent=2, default=str))
        writers[b] = (run_dir(b) / "steps.jsonl").open("w")

    n = 0
    for row in P.iter_steps(files, set(tasks)):
        t0 = time.perf_counter()
        pos_c = [json.loads(c) for c in row["pos_candidates"]]
        neg = [json.loads(c) for c in row["neg_candidates"]]
        rng = __import__("random").Random(f"{dev['sample_seed']}:{row['action_uid']}")
        cands = pos_c + rng.sample(neg, min(max(a["n_candidates"] - len(pos_c), 0), len(neg)))
        rng.shuffle(cands)
        pos_ids = {c["backend_node_id"] for c in pos_c}
        try:
            tree = lxml_html.fromstring(row["cleaned_html"])
        except Exception:
            tree = None
        descs = [P.describe(c, tree) for c in cands]
        bbox = json.loads(pos_c[0]["attributes"]).get("bounding_box_rect") if pos_c else None
        image = P.crop_image(row["screenshot"]["bytes"], bbox, vp["width"], vp["height"], a["crop"])
        full_h = Image.open(io.BytesIO(row["screenshot"]["bytes"])).size[1]
        top = 0
        if a["crop"] == "target" and bbox:
            x, y, w, h = (float(v) for v in bbox.split(","))
            top = int(min(max(y + h / 2 - vp["height"] / 2, 0), max(full_h - vp["height"], 0)))
        W, H = image.size
        owners: list = []
        _, dom_lines = R.viewport_elements(row, tree, top, W, H, a["dom_max_chars"], owners)
        env_ms = (time.perf_counter() - t0) * 1000

        enc_ref = pr.encode(pr.prepare(R.build_messages(row, descs, dom_lines, image)))
        gh, gw = enc_ref.grid_hw
        Nv = enc_ref.visual_pos.numel()
        feat = enc_ref.inputs_embeds[0, enc_ref.visual_pos]
        ds = enc_ref.deepstack
        owner = assign_cells(owners, gh, gw, H, W)
        line_groups = {li: np.flatnonzero(owner == li) for li in range(len(dom_lines))}
        line_groups = {k: v for k, v in line_groups.items() if len(v)}
        resid = np.flatnonzero(owner < 0)
        kept = np.sort(np.concatenate([v for v in line_groups.values()])) if line_groups else np.zeros(0, np.int64)

        ts = time.perf_counter()
        ref_m, _ = build(pr, row, descs, dom_lines, image, feat, ds, gh, gw, np.arange(Nv), {})
        assert torch.equal(ref_m.input_ids, enc_ref.input_ids), "manual ids != processor ids"
        assert torch.equal(ref_m.position_ids, enc_ref.position_ids), "manual positions != get_rope_index"
        assert torch.equal(ref_m.inputs_embeds, enc_ref.inputs_embeds)
        plans = {
            "generic_current": ref_m,
            "interleave": build(pr, row, descs, dom_lines, image, feat, ds, gh, gw, resid, line_groups)[0],
            "interleave_only": build(pr, row, descs, dom_lines, image, feat, ds, gh, gw, None, line_groups)[0],
            "block_same_cells": build(pr, row, descs, dom_lines, image, feat, ds, gh, gw, kept, {})[0],
        }
        cfeat, cds, crop_ms = crop_features(pr, image, line_groups, gh, gw, feat, ds)
        plans["interleave_crop"] = build(pr, row, descs, dom_lines, image, cfeat, cds, gh, gw, resid, line_groups)[0]
        plans["interleave_crop_only"] = build(pr, row, descs, dom_lines, image, cfeat, cds, gh, gw, None,
                                              line_groups)[0]
        build_ms = (time.perf_counter() - ts) * 1000 / len(plans)
        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        for b, enc in plans.items():
            res = pr.generate(enc, max_new_tokens=dec["max_new_tokens"])
            enc_ms = enc_ref.encoder_ms + (crop_ms if "crop" in b else 0.0)
            letter, op, val = P.parse(res["text"])
            chosen = cands[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cands)] else None
            pred_str = P.op_string(op, val)
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            nvis = enc.visual_pos.numel()
            S = enc.input_ids.shape[1]
            rec = {
                "episode_id": row["annotation_id"], "benchmark": BENCH, "task_id": row["annotation_id"],
                "seed": dev["sample_seed"], "baseline": b, "model": model_id, "run_idx": args.run,
                "step": int(row["target_action_index"]), "action_uid": row["action_uid"], "mode": "na",
                "tok_protected": None, "tok_memory": None, "tok_current_text": S - nvis, "tok_current_visual": nvis,
                "tok_generated": res["n_generated"], "tok_prompt_total": S,
                "cache_len_before": None, "cache_len_after": None, "evicted_tokens": None,
                "dropped_observations": None,
                "ttft_ms": enc_ms + build_ms + res["prefill_ms"], "prefill_ms": res["prefill_ms"],
                "decode_ms": res["decode_ms"], "encoder_ms": enc_ms, "compression_ms": build_ms,
                "env_ms": env_ms,
                "step_total_ms": enc_ms + build_ms + res["prefill_ms"] + res["decode_ms"],
                "prefill_flops_est": None, "decode_flops_est": None,
                "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "action": res["text"], "action_valid": chosen is not None and op is not None, "error": None,
                "obs_snapshot_path": None,
                "n_candidates": len(cands), "gold_op": gold_str, "pred_op": pred_str, "element_correct": ele_ok,
                "op_f1": P.token_f1(pred_str, gold_str),
                "step_success": ele_ok and P.norm(pred_str) == P.norm(gold_str),
                "website": row["website"], "domain": row["domain"],
                "n_line_groups": len(line_groups), "n_cells_in_lines": int(len(kept)), "n_cells_residual": int(len(resid)),
                "n_dom_lines": len(dom_lines), "n_visual_total": Nv, "crop_encoder_ms": crop_ms,
            }
            writers[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
        for f in writers.values():
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] groups={len(line_groups)} in_lines={len(kept)} residual={len(resid)}", flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in writers.values():
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
