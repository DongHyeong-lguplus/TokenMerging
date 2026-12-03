"""MM-Mind2Web dev_subset: merge (instead of select/drop) viewport-DOM tokens. Result id:
`mm_mind2web_dev_vpdom_merge`. Same prompt / backend / prunable DOM tokens as m2w_inner.py; image untouched.

Merging rules (merged token = mean of its group, placed at one member's original position):
  dpc   DPC-kNN clusters over all prunable DOM tokens (FlashVID merging without the ADTS selection, alpha=0);
        the cluster mean goes into the cluster centre token
  line  within each DOM line, the line's prunable tokens are split into round(frac * n) contiguous chunks
        (at least 1); the chunk mean goes into the chunk's LAST token (it then follows everything it
        summarises, consistent with causal attention)
Stages: L0 = on the input embeddings (before layer 0), L2 = on hidden states before LLM layer 2.

Conditions: generic_current, dom_dpc_L0_k25, dom_dpc_L2_k25, dom_dpc_L2_k50, dom_line_L0_k25, dom_line_L2_k25,
dom_line_L2_k50, markup_line_L2_k25 (= dom_markup_emb from m2w_inner, then line merge of the remaining
prunable DOM tokens at L2 with the same 25% budget per line).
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

import m2w_inner as I  # noqa: E402
import m2w_patchdrop as R  # noqa: E402
import m2w_pilot as P  # noqa: E402
import m2w_progressive as G  # noqa: E402
from wac.backends.qwen3vl_prune import Qwen3VLPruner  # noqa: E402
from wac.input import flashvid_ops as F  # noqa: E402
from wac.input import textdedup as T  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_merge"
CONDS = ["generic_current", "dom_dpc_L0_k25", "dom_dpc_L2_k25", "dom_dpc_L2_k50", "dom_line_L0_k25",
         "dom_line_L2_k25", "dom_line_L2_k50", "markup_line_L2_k25"]


def line_groups(seq_idx: np.ndarray, line_of: np.ndarray, frac: float):
    """seq_idx: prunable DOM sequence indices (sorted), line_of: their line ids -> list of index arrays
    (contiguous chunks within a line)."""
    out = []
    for li in np.unique(line_of):
        idx = seq_idx[line_of == li]
        m = max(1, round(frac * len(idx)))
        out += [c for c in np.array_split(idx, m) if len(c)]
    return out


def dpc_groups(feats: torch.Tensor, seq_idx: np.ndarray, frac: float):
    k = max(1, round(frac * len(seq_idx)))
    cid, centres = F.dpc_knn(feats, k, min(7, k))
    cid, centres = cid.cpu().numpy(), centres.cpu().numpy()
    return [(seq_idx[cid == c], seq_idx[centres[c]]) for c in range(len(centres))]


def apply_groups(h: torch.Tensor, groups, rank: torch.Tensor):
    """groups: list of (member seq idx, target seq idx); h over the current sequence; rank maps original
    seq idx -> current index. Returns (keep mask over current seq, new h)."""
    keep = torch.ones(h.shape[1], dtype=torch.bool, device=h.device)
    h_new = h.clone()
    for mem, tgt in groups:
        mi = rank[torch.as_tensor(mem, device=h.device)]
        mi = mi[mi >= 0]
        if len(mi) == 0:
            continue
        ti = rank[int(tgt)]
        h_new[0, ti] = h[0, mi].float().mean(0).to(h.dtype)
        keep[mi] = False
        keep[ti] = True
    return keep, h_new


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
    src_cfg = json.loads(Path(str(I.SRC).format(model=model_id, run=args.run)).read_text())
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
    offs = G.ByteOffsets(pr.processor.tokenizer)
    hw = {"gpu_model": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "source_args": a, "model_snapshot": os.environ.get("MODEL_REV"), "dev_subset": dev,
           "viewport": vp, "decoding": dec, "hardware": hw, "tasks": tasks}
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

        enc = pr.encode(pr.prepare(R.build_messages(row, descs, dom_lines, image)))
        S = enc.input_ids.shape[1]
        Nv = enc.visual_pos.numel()
        full, starts, _ = offs(enc.input_ids[0].tolist())
        line_of, dom_prun, _ = G.dom_token_map(full, starts, starts, dom_lines, protected)
        markup = I.markup_tokens(full, starts, dom_lines, protected)
        didx = np.flatnonzero(dom_prun)
        dline = line_of[didx]
        nd = len(didx)
        didx_nm = np.flatnonzero(dom_prun & ~markup)
        dline_nm = line_of[didx_nm]
        timers = {}

        def emb_merge(groups):
            """Embedding-stage merge -> (keep_seq, embed_override)."""
            keep = torch.ones(S, dtype=torch.bool, device=pr.device)
            rows, tgts = [], []
            for mem, tgt in groups:
                keep[torch.as_tensor(mem, device=pr.device)] = False
                keep[int(tgt)] = True
                rows.append(enc.inputs_embeds[0, torch.as_tensor(mem, device=pr.device)].float().mean(0))
                tgts.append(int(tgt))
            return keep, (torch.as_tensor(tgts, device=pr.device), torch.stack(rows))

        def layer_op(kind, frac, seq_idx, lof):
            def fn(ctx):
                t_ = time.perf_counter()
                cur, h = ctx["cur"], ctx["h"]
                rank = torch.full((S,), -1, dtype=torch.long, device=pr.device)
                rank[cur] = torch.arange(len(cur), device=pr.device)
                if kind == "line":
                    groups = [(g, g[-1]) for g in line_groups(seq_idx, lof, frac)]
                else:
                    ci = rank[torch.as_tensor(seq_idx, device=pr.device)]
                    groups = dpc_groups(h[0, ci], seq_idx, frac)
                keep, h_new = apply_groups(h, groups, rank)
                timers["ms"] = (time.perf_counter() - t_) * 1000
                return keep, h_new
            return fn

        t_ = time.perf_counter()
        g_line0 = [(g, g[-1]) for g in line_groups(didx, dline, 0.25)]
        k_line0, o_line0 = emb_merge(g_line0)
        line0_ms = (time.perf_counter() - t_) * 1000
        t_ = time.perf_counter()
        g_dpc0 = dpc_groups(enc.inputs_embeds[0, torch.as_tensor(didx, device=pr.device)], didx, 0.25)
        k_dpc0, o_dpc0 = emb_merge(g_dpc0)
        dpc0_ms = (time.perf_counter() - t_) * 1000
        # markup removal then line merge of the rest with the same per-line 25% of the ORIGINAL prunable count
        frac_nm = {}
        mk = torch.as_tensor(~markup, device=pr.device)

        plans = {
            "generic_current": (dict(), 0.0),
            "dom_dpc_L0_k25": (dict(keep_seq=k_dpc0, embed_override=o_dpc0), dpc0_ms),
            "dom_dpc_L2_k25": (dict(ops={2: layer_op("dpc", 0.25, didx, dline)}), None),
            "dom_dpc_L2_k50": (dict(ops={2: layer_op("dpc", 0.5, didx, dline)}), None),
            "dom_line_L0_k25": (dict(keep_seq=k_line0, embed_override=o_line0), line0_ms),
            "dom_line_L2_k25": (dict(ops={2: layer_op("line", 0.25, didx, dline)}), None),
            "dom_line_L2_k50": (dict(ops={2: layer_op("line", 0.5, didx, dline)}), None),
        }
        # per-line budget for the combo: round(0.25 * original line length) chunks over the non-markup tokens
        g_combo = []
        for li in np.unique(dline_nm):
            idx = didx_nm[dline_nm == li]
            m = min(len(idx), max(1, round(0.25 * int((dline == li).sum()))))
            g_combo += [c for c in np.array_split(idx, m) if len(c)]

        def combo_op(ctx):
            t_ = time.perf_counter()
            cur, h = ctx["cur"], ctx["h"]
            rank = torch.full((S,), -1, dtype=torch.long, device=pr.device)
            rank[cur] = torch.arange(len(cur), device=pr.device)
            keep, h_new = apply_groups(h, [(g, g[-1]) for g in g_combo], rank)
            timers["ms"] = (time.perf_counter() - t_) * 1000
            return keep, h_new
        plans["markup_line_L2_k25"] = (dict(keep_seq=mk, ops={2: combo_op}), None)

        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        for b in CONDS:
            kw, cms = plans[b]
            timers.clear()
            res = pr.generate_ops(enc, max_new_tokens=dec["max_new_tokens"], **kw)
            cms = timers.get("ms", 0.0) if cms is None else cms
            letter, op, val = P.parse(res["text"])
            chosen = cands[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cands)] else None
            pred_str = P.op_string(op, val)
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            rec = {
                "episode_id": row["annotation_id"], "benchmark": BENCH, "task_id": row["annotation_id"],
                "seed": dev["sample_seed"], "baseline": b, "model": model_id, "run_idx": args.run,
                "step": int(row["target_action_index"]), "action_uid": row["action_uid"], "mode": "na",
                "tok_protected": None, "tok_memory": None,
                "tok_current_text": res["n_prompt_embed"] - Nv, "tok_current_visual": Nv,
                "tok_generated": res["n_generated"], "tok_prompt_total": res["n_prompt_embed"],
                "cache_len_before": None, "cache_len_after": None, "evicted_tokens": None,
                "dropped_observations": None,
                "ttft_ms": enc.encoder_ms + cms + res["prefill_ms"], "prefill_ms": res["prefill_ms"],
                "decode_ms": res["decode_ms"], "encoder_ms": enc.encoder_ms, "compression_ms": cms, "env_ms": env_ms,
                "step_total_ms": enc.encoder_ms + cms + res["prefill_ms"] + res["decode_ms"],
                "prefill_flops_est": None, "decode_flops_est": None,
                "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "action": res["text"], "action_valid": chosen is not None and op is not None, "error": None,
                "obs_snapshot_path": None,
                "n_candidates": len(cands), "gold_op": gold_str, "pred_op": pred_str, "element_correct": ele_ok,
                "op_f1": P.token_f1(pred_str, gold_str),
                "step_success": ele_ok and P.norm(pred_str) == P.norm(gold_str),
                "website": row["website"], "domain": row["domain"],
                "n_prompt_after_ops": res["n_prompt_kept"], "n_prompt_original": S, "n_dom_prunable": nd,
                "n_markup_tokens": int(markup.sum()),
            }
            writers[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
        for f in writers.values():
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] S={S} dom_prunable={nd} line_groups={len(g_line0)} combo_groups={len(g_combo)}", flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in writers.values():
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
