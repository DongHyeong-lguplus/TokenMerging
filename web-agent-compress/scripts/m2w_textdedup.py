"""MM-Mind2Web dev_subset: drop *DOM text* that the screenshot already shows (text side of the
DOM/screenshot overlap; mirror of m2w_patchdrop.py). Result id: `mm_mind2web_dev_vpdom_text`.

Same prompt, crop, candidates and backend as `mm_mind2web_dev_vpdom`; judge thresholds are read from
that run's run_config.json so both sides use the identical overlap judgment.
Only the "Visible page elements (viewport DOM)" section is reduced. The candidate list (action space)
and lines of interactive elements / candidates are never dropped.

Conditions (per step):
  generic_current     reference (screenshot + full viewport DOM)
  text_dedup          drop text-redundant DOM lines (textdedup.redundant_lines), screenshot intact
  text_random         drop random unprotected DOM lines, >= same token count
  text_and_overlap    drop text-redundant lines AND all overlap patches (both copies gone; control)
  complement          per element keep one channel (textdedup.complement)
  complement_random   random lines (>= same tokens) + random patches (same count) as complement
  dom_none            no viewport DOM section at all (screenshot + candidates)
"""

from __future__ import annotations

import argparse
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
from wac.backends.qwen3vl_prune import Qwen3VLPruner  # noqa: E402
from wac.input import overlap as O  # noqa: E402
from wac.input import textdedup as T  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_text"
SRC = REPO / "results/mm_mind2web_dev_vpdom/generic_current/{model}/run{run}/run_config.json"
CONDS = ["generic_current", "text_dedup", "text_random", "text_and_overlap", "complement",
         "complement_random", "dom_none"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--min-text-px", type=float, default=10.0,
                    help="text bbox height below this is not trusted to be legible in the screenshot")
    ap.add_argument("--limit-steps", type=int, default=None)
    ap.add_argument("--out-root", default=str(REPO / "results"))
    args = ap.parse_args()

    bench = P.load_yaml("benchmarks.yaml")
    bl = P.load_yaml("baselines.yaml")
    models = P.load_yaml("models.yaml")["models"]
    proto = P.load_yaml("protocol.yaml")
    model_id = args.model or bl["defaults"]["model"]
    src_cfg_path = Path(str(SRC).format(model=model_id, run=args.run))
    src_cfg = json.loads(src_cfg_path.read_text())
    a = src_cfg["args"]
    params = O.JudgeParams(**src_cfg["judge_params"])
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
    assert tasks == src_cfg["tasks"], "task sample differs from the patch-drop run"

    pr = Qwen3VLPruner(models[model_id]["hf_id"])
    tok = pr.processor.tokenizer
    hw = {"gpu_model": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "judge_params_from": str(src_cfg_path.relative_to(REPO)),
           "judge_params": params.__dict__, "source_args": a, "model_snapshot": os.environ.get("MODEL_REV"),
           "dev_subset": dev, "viewport": vp, "decoding": dec, "hardware": hw, "tasks": tasks,
           "protected": {"tags": T.INTERACTIVE_TAGS, "roles": T.INTERACTIVE_ROLES, "in_link": True,
                         "candidates": True}}
    writers = {}
    for b in CONDS:
        run_dir(b).mkdir(parents=True, exist_ok=True)
        (run_dir(b) / "run_config.json").write_text(json.dumps({**cfg, "baseline": b}, indent=2, default=str))
        writers[b] = (run_dir(b) / "steps.jsonl").open("w")

    n = 0
    for row in P.iter_steps(files, set(tasks)):
        t0 = time.perf_counter()
        pos = [json.loads(c) for c in row["pos_candidates"]]
        neg = [json.loads(c) for c in row["neg_candidates"]]
        rng = __import__("random").Random(f"{dev['sample_seed']}:{row['action_uid']}")
        cands = pos + rng.sample(neg, min(max(a["n_candidates"] - len(pos), 0), len(neg)))
        rng.shuffle(cands)
        pos_ids = {c["backend_node_id"] for c in pos}
        cand_bids = {c["backend_node_id"] for c in cands}
        try:
            tree = lxml_html.fromstring(row["cleaned_html"])
        except Exception:
            tree = None
        descs = [P.describe(c, tree) for c in cands]
        bbox = json.loads(pos[0]["attributes"]).get("bounding_box_rect") if pos else None
        image = P.crop_image(row["screenshot"]["bytes"], bbox, vp["width"], vp["height"], a["crop"])
        full_h = Image.open(__import__("io").BytesIO(row["screenshot"]["bytes"])).size[1]
        top = 0
        if a["crop"] == "target" and bbox:
            x, y, w, h = (float(v) for v in bbox.split(","))
            top = int(min(max(y + h / 2 - vp["height"] / 2, 0), max(full_h - vp["height"], 0)))
        W, H = image.size
        owners: list = []
        elements, dom_lines = R.viewport_elements(row, tree, top, W, H, a["dom_max_chars"], owners)
        env_ms = (time.perf_counter() - t0) * 1000
        lines = [T.Line(e, s, len(tok(s + "\n", add_special_tokens=False)["input_ids"]))
                 for e, s in zip(owners, dom_lines)]
        tok_dom_total = sum(ln.n_tokens for ln in lines)

        enc_ref = pr.encode(pr.prepare(R.build_messages(row, descs, dom_lines, image)))
        gh, gw = enc_ref.grid_hw
        Nv = enc_ref.visual_pos.numel()
        tj = time.perf_counter()
        J = O.judge(np.asarray(image), elements, gh, gw, params)
        judge_ms = (time.perf_counter() - tj) * 1000
        ptype = O.page_type(elements, W * H, a["img_area_frac"], a["min_table_cells"], a["min_form_fields"])

        ts = time.perf_counter()
        red = T.redundant_lines(lines, params, cand_bids, W, H, args.min_text_px)
        red_ms = (time.perf_counter() - ts) * 1000
        tok_red = sum(lines[i].n_tokens for i in red)
        ts = time.perf_counter()
        comp_lines, comp_cells = T.complement(lines, red, J, H, W, params)
        comp_ms = (time.perf_counter() - ts) * 1000
        seed = int.from_bytes(row["action_uid"].encode()[:8].ljust(8, b"0"), "little")
        nrng = np.random.default_rng(seed)
        rnd_lines = T.select_text_random(lines, cand_bids, tok_red, nrng)
        tok_comp = sum(lines[i].n_tokens for i in comp_lines)
        crnd_lines = T.select_text_random(lines, cand_bids, tok_comp, nrng)
        crnd_cells = O.select_random(Nv, len(comp_cells), nrng)
        overlap_cells = np.flatnonzero(J.mask("overlap"))
        protected_lines = {i for i, ln in enumerate(lines) if T.is_protected(ln.element, cand_bids)}

        plans = {  # name: (dropped line idx or None=all, dropped cell idx, compression_ms)
            "generic_current": ([], np.array([], np.int64), 0.0),
            "text_dedup": (red, np.array([], np.int64), judge_ms + red_ms),
            "text_random": (rnd_lines, np.array([], np.int64), 0.0),
            "text_and_overlap": (red, overlap_cells, judge_ms + red_ms),
            "complement": (comp_lines, comp_cells, judge_ms + red_ms + comp_ms),
            "complement_random": (crnd_lines, crnd_cells, 0.0),
            "dom_none": (None, np.array([], np.int64), 0.0),
        }
        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        cache = {}
        for b, (dl, dc, cms) in plans.items():
            if dl is not None:
                assert not (set(dl) & protected_lines) or b == "dom_none", b   # never_drop
            kept = [] if dl is None else [s for i, s in enumerate(dom_lines) if i not in set(dl)]
            key = (tuple(kept), tuple(dc.tolist()))
            if key not in cache:
                enc = enc_ref if dl is not None and not dl else pr.encode(
                    pr.prepare(R.build_messages(row, descs, kept, image)))
                res = pr.generate(enc, drop_vis=torch.as_tensor(dc) if len(dc) else None, drop_layer=0,
                                  max_new_tokens=dec["max_new_tokens"])
                cache[key] = (res, enc.encoder_ms, b)
            res, enc_ms, first = cache[key]
            letter, op, val = P.parse(res["text"])
            chosen = cands[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cands)] else None
            pred_str = P.op_string(op, val)
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            n_drop_lines = len(dom_lines) if dl is None else len(dl)
            tok_drop_dom = tok_dom_total if dl is None else sum(lines[i].n_tokens for i in dl)
            rec = {
                "episode_id": row["annotation_id"], "benchmark": BENCH, "task_id": row["annotation_id"],
                "seed": dev["sample_seed"], "baseline": b, "model": model_id, "run_idx": args.run,
                "step": int(row["target_action_index"]), "action_uid": row["action_uid"], "mode": "na",
                "tok_protected": None, "tok_memory": None,
                "tok_current_text": res["n_prompt_full"] - Nv, "tok_current_visual": Nv - res["n_visual_dropped"],
                "tok_generated": res["n_generated"],
                "tok_prompt_total": res["n_prompt_full"] - res["n_visual_dropped"],
                "cache_len_before": None, "cache_len_after": None, "evicted_tokens": None,
                "dropped_observations": None,
                "ttft_ms": enc_ms + cms + res["prefill_ms"], "prefill_ms": res["prefill_ms"],
                "decode_ms": res["decode_ms"], "encoder_ms": enc_ms, "compression_ms": cms, "env_ms": env_ms,
                "step_total_ms": enc_ms + cms + res["prefill_ms"] + res["decode_ms"],
                "prefill_flops_est": None, "decode_flops_est": None,
                "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "action": res["text"], "action_valid": chosen is not None and op is not None, "error": None,
                "obs_snapshot_path": None,
                "n_candidates": len(cands), "gold_op": gold_str, "pred_op": pred_str, "element_correct": ele_ok,
                "op_f1": P.token_f1(pred_str, gold_str),
                "step_success": ele_ok and P.norm(pred_str) == P.norm(gold_str),
                "website": row["website"], "domain": row["domain"],
                "n_dom_lines": len(dom_lines), "n_dom_lines_dropped": n_drop_lines, "tok_dom_total": tok_dom_total,
                "tok_dom_dropped": tok_drop_dom, "n_dom_redundant": len(red), "tok_dom_redundant": tok_red,
                "n_dom_protected": len(protected_lines),
                "n_visual_total": Nv, "n_visual_dropped": res["n_visual_dropped"], "cell_counts": J.counts,
                "page_type": ptype, "judge_ms": judge_ms, "grid_hw": [gh, gw],
                "reused_output_of": None if first == b else first,
                "dropped_dom_bids": [] if dl is None else [lines[i].element.bid for i in dl],
            }
            writers[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
        for f in writers.values():
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] dom_tok={tok_dom_total} red={len(red)}/{len(lines)} ({tok_red} tok) "
                  f"comp: lines={len(comp_lines)} cells={len(comp_cells)}", flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in writers.values():
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
