"""MM-Mind2Web dev_subset: reduce DOM tokens (and image tokens) at the embedding stage / inside the LLM,
including a FlashVID-style port. Result id: `mm_mind2web_dev_vpdom_inner`.

Same prompt / crop / candidates / backend as `mm_mind2web_dev_vpdom`. Prunable DOM tokens are the
viewport-DOM tokens except the "[bid] <tag attrs>" prefix of protected lines (interactive elements and
candidates; input_routing.yaml never_drop). The candidate list (action space) is never touched.

Conditions:
  generic_current        reference
  dom_markup_emb         drop the "[bid] <tag attrs>" prefix tokens of unprotected DOM lines at the
                         embedding stage (positions of the remaining tokens unchanged)
  dom_markup_text        the same prefixes removed from the prompt text (re-tokenized, positions shift)
  dom_fastv_L2_k50/k25   keep 50% / 25% of prunable DOM tokens before LLM layer 2, by last-token attention at
                         layer 1 (FastV), image untouched
  dom_random_L2_k25      random 25% (control)
  dom_flashvid_L2_k25    FlashVID on DOM hidden states before layer 2: ADTS (70% of the budget, attention =
                         last-token attention at layer 1) + DPC-kNN clusters of the rest merged into centres
  img_flashvid_v25       FlashVID on the screenshot at the vision side: ViT last-block attention + ADTS +
                         DPC-kNN merge, 25% of 880 visual tokens kept (220), DOM untouched
  img_flashvid_full      FlashVID defaults for the LLM side: vision-side 25% x expansion 1.25 (275), then
                         FastV keep 30% of those before layer 20
  both_flashvid          img_flashvid_v25 + dom_flashvid_L2_k25
"""

from __future__ import annotations

import argparse
import io
import json
import math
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
import m2w_progressive as G  # noqa: E402
from wac.backends.qwen3vl_prune import Qwen3VLPruner  # noqa: E402
from wac.input import flashvid_ops as F  # noqa: E402
from wac.input import textdedup as T  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_inner"
SRC = REPO / "results/mm_mind2web_dev_vpdom/generic_current/{model}/run{run}/run_config.json"
CONDS = ["generic_current", "dom_markup_emb", "dom_markup_text", "dom_fastv_L2_k50", "dom_fastv_L2_k25",
         "dom_random_L2_k25", "dom_flashvid_L2_k25", "img_flashvid_v25", "img_flashvid_full", "both_flashvid"]
DOM_LAYER = 2
FV = {"retention": 0.25, "alpha": 0.7, "expansion": 1.25, "llm_layer": 20, "llm_retention": 0.3}  # FlashVidConfig


def markup_tokens(full: bytes, starts, dom_lines, protected):
    """(S,) bool: tokens of the '[bid] <tag attrs>' prefix of unprotected lines."""
    m = np.zeros(len(starts), bool)
    h = full.find(G.DOM_HEAD)
    cursor = h + len(G.DOM_HEAD)
    for li, s in enumerate(dom_lines):
        b = s.encode()
        at = full.find(b, cursor)
        assert at == cursor
        cut = at + b.index(b">") + 1
        if not protected[li]:
            m |= (starts >= at) & (starts < cut)
        cursor = at + len(b) + 1
    return m


def strip_prefix(line: str) -> str:
    return line[line.index(">") + 1:].strip()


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
    tok = pr.processor.tokenizer
    offs = G.ByteOffsets(tok)
    hw = {"gpu_model": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "source_args": a, "model_snapshot": os.environ.get("MODEL_REV"), "dev_subset": dev,
           "viewport": vp, "decoding": dec, "hardware": hw, "tasks": tasks, "dom_layer": DOM_LAYER, "flashvid": FV,
           "flashvid_ref": "github.com/Fanziyang-v/FlashVID@983cce6 (ported, see src/wac/input/flashvid_ops.py)"}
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
        cand_bids = {c["backend_node_id"] for c in cands}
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
        protected = [T.is_protected(e, cand_bids) for e in owners]

        inputs = pr.prepare(R.build_messages(row, descs, dom_lines, image))
        enc = pr.encode(inputs)
        S = enc.input_ids.shape[1]
        Nv = enc.visual_pos.numel()
        ids = enc.input_ids[0].tolist()
        full, starts, _ = offs(ids)
        _, dom_prun, _ = G.dom_token_map(full, starts, starts, dom_lines, protected)
        markup = markup_tokens(full, starts, dom_lines, protected)
        dom_idx = torch.as_tensor(np.flatnonzero(dom_prun), device=pr.device)
        nd = len(dom_idx)

        # vision-side FlashVID (shared by the img_* conditions)
        torch.cuda.synchronize(); tv = time.perf_counter()
        vattn = pr.vit_last_attention(inputs)
        vfeat = enc.inputs_embeds[0, enc.visual_pos]
        b25 = math.ceil(Nv * FV["retention"])
        k25, f25 = F.flashvid_single(vfeat, vattn, b25, FV["alpha"])
        bexp = math.ceil(Nv * FV["retention"] * FV["expansion"])
        kexp, fexp = F.flashvid_single(vfeat, vattn, bexp, FV["alpha"])
        torch.cuda.synchronize(); vis_ms = (time.perf_counter() - tv) * 1000

        def vis_keep(kept_cells):
            keep = torch.ones(S, dtype=torch.bool, device=pr.device)
            drop = torch.ones(Nv, dtype=torch.bool, device=pr.device)
            drop[kept_cells] = False
            keep[enc.visual_pos[drop]] = False
            return keep

        timers = {}

        def dom_op(kind, frac, seed=0):
            def fn(ctx):
                t_ = time.perf_counter()
                cur, h = ctx["cur"], ctx["h"]
                rank = torch.full((S,), -1, dtype=torch.long, device=pr.device)
                rank[cur] = torch.arange(len(cur), device=pr.device)
                dpos = rank[dom_idx]
                dpos = dpos[dpos >= 0]
                k = round(frac * nd)
                keep = torch.ones(len(cur), dtype=torch.bool, device=pr.device)
                h_new = None
                if k < len(dpos):
                    if kind == "fastv":
                        sel = dpos[torch.topk(ctx["scores"][dpos], k).indices]
                    elif kind == "random":
                        g = torch.Generator(device="cpu").manual_seed(seed)
                        sel = dpos[torch.randperm(len(dpos), generator=g)[:k].to(pr.device)]
                    else:  # flashvid
                        ki, kf = F.flashvid_single(h[0, dpos], ctx["scores"][dpos], k, FV["alpha"])
                        sel = dpos[ki]
                        h_new = h.clone()
                        h_new[0, sel] = kf.to(h.dtype)
                    keep[dpos] = False
                    keep[sel] = True
                timers["dom_ms"] = (time.perf_counter() - t_) * 1000
                return keep, h_new
            return fn

        def vis_llm_op(frac):
            def fn(ctx):
                cur = ctx["cur"]
                isv = torch.zeros(S, dtype=torch.bool, device=pr.device)
                isv[enc.visual_pos] = True
                vpos = torch.nonzero(isv[cur]).squeeze(-1)
                k = math.ceil(len(vpos) * frac)
                keep = torch.ones(len(cur), dtype=torch.bool, device=pr.device)
                keep[vpos] = False
                keep[vpos[torch.topk(ctx["scores"][vpos], k).indices]] = True
                return keep, None
            return fn

        seed = int.from_bytes(row["action_uid"].encode()[:8].ljust(8, b"0"), "little")
        mk = torch.as_tensor(~markup, device=pr.device)
        plans = {
            "generic_current": dict(),
            "dom_markup_emb": dict(keep_seq=mk),
            "dom_fastv_L2_k50": dict(ops={DOM_LAYER: dom_op("fastv", 0.5)}),
            "dom_fastv_L2_k25": dict(ops={DOM_LAYER: dom_op("fastv", 0.25)}),
            "dom_random_L2_k25": dict(ops={DOM_LAYER: dom_op("random", 0.25, seed)}),
            "dom_flashvid_L2_k25": dict(ops={DOM_LAYER: dom_op("flashvid", 0.25)}),
            "img_flashvid_v25": dict(keep_seq=vis_keep(k25), embed_override=(enc.visual_pos[k25], f25)),
            "img_flashvid_full": dict(keep_seq=vis_keep(kexp), embed_override=(enc.visual_pos[kexp], fexp),
                                      ops={FV["llm_layer"]: vis_llm_op(FV["llm_retention"])}),
            "both_flashvid": dict(keep_seq=vis_keep(k25), embed_override=(enc.visual_pos[k25], f25),
                                  ops={DOM_LAYER: dom_op("flashvid", 0.25)}),
        }
        vis_in = {b: Nv for b in CONDS}                     # visual tokens entering layer 0
        vis_in.update(img_flashvid_v25=len(k25), img_flashvid_full=len(kexp), both_flashvid=len(k25))
        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        results = {}
        for b, kw in plans.items():
            timers.clear()
            res = pr.generate_ops(enc, max_new_tokens=dec["max_new_tokens"], **kw)
            cms = (vis_ms if b.startswith(("img_", "both_")) else 0.0) + timers.get("dom_ms", 0.0)
            results[b] = (res, enc.encoder_ms, cms)
        # text-level markup removal (re-tokenized prompt)
        lines_t = [strip_prefix(s) if not p_ else s for s, p_ in zip(dom_lines, protected)]
        enc_t = pr.encode(pr.prepare(R.build_messages(row, descs, lines_t, image)))
        results["dom_markup_text"] = (pr.generate_ops(enc_t, max_new_tokens=dec["max_new_tokens"]),
                                      enc_t.encoder_ms, 0.0)

        for b in CONDS:
            res, enc_ms, cms = results[b]
            letter, op, val = P.parse(res["text"])
            chosen = cands[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cands)] else None
            pred_str = P.op_string(op, val)
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            Sb = res["n_prompt_full"]
            rec = {
                "episode_id": row["annotation_id"], "benchmark": BENCH, "task_id": row["annotation_id"],
                "seed": dev["sample_seed"], "baseline": b, "model": model_id, "run_idx": args.run,
                "step": int(row["target_action_index"]), "action_uid": row["action_uid"], "mode": "na",
                "tok_protected": None, "tok_memory": None,
                "tok_current_text": res["n_prompt_embed"] - vis_in[b], "tok_current_visual": vis_in[b],
                "tok_generated": res["n_generated"], "tok_prompt_total": res["n_prompt_embed"],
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
                "n_prompt_after_ops": res["n_prompt_kept"], "n_prompt_original": S, "n_dom_prunable": nd,
                "n_markup_tokens": int(markup.sum()), "n_visual_total": Nv, "n_visual_final": Nv - res["n_visual_dropped"],
            }
            writers[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
        for f in writers.values():
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] S={S} dom_prunable={nd} markup={int(markup.sum())} vis_ms={vis_ms:.0f}", flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in writers.values():
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
