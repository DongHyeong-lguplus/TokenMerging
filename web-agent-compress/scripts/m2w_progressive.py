"""MM-Mind2Web dev_subset: progressive (layer-wise) dropping of image AND viewport-DOM tokens inside the
LLM, query-side tokens always kept. Result id: `mm_mind2web_dev_vpdom_prog`.

Same prompt / crop / candidates / backend as `mm_mind2web_dev_vpdom` (judge thresholds read from its
run_config.json). Token roles in the prompt:
  query side (never dropped): system, task, previous actions, candidate list, question, chat template,
                              and the "[bid] <tag attrs>" prefix of protected (interactive/candidate) DOM lines
  prunable:                   image tokens (group 0), viewport-DOM tokens (group 1)
Conditions: generic_current + for each schedule in --schedules, score x pool:
  last_joint / last_group   FastV score (last prompt token attention at layer L-1); one ranking over
                            image+DOM ("joint", lets the model choose the modality) or per modality ("group")
  tail_joint / tail_group   mean attention of the question tail ("What is the next action?" + template)
  random_group              random among alive tokens, per modality (control)
Per step the alive mask after every stage is saved to _progressive/run<k>/<action_uid>.npz with the
token -> DOM line / image cell maps, for the per-layer survival analysis (scripts/progressive_analysis.py).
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
from wac.backends.qwen3vl_prune import Qwen3VLPruner  # noqa: E402
from wac.input import overlap as O  # noqa: E402
from wac.input import textdedup as T  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_prog"
SRC = REPO / "results/mm_mind2web_dev_vpdom/generic_current/{model}/run{run}/run_config.json"
DOM_HEAD = b"Visible page elements (viewport DOM):\n"
TAIL_HEAD = b"\n\nWhat is the next action?"
VARIANTS = [("last", "joint"), ("last", "group"), ("tail", "joint"), ("tail", "group"), ("random", "group")]


def parse_schedule(s: str) -> list[tuple[int, float]]:
    """'9:0.5,18:0.25,27:0.125' -> [(9, .5), (18, .25), (27, .125)]"""
    return [(int(a), float(b)) for a, b in (x.split(":") for x in s.split(","))]


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level BPE byte -> printable unicode map (Qwen tokenizers use the same scheme)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class ByteOffsets:
    """Exact byte span of every token of a Qwen (byte-level BPE) sequence."""

    def __init__(self, tok):
        self.tok = tok
        self.dec = {v: k for k, v in bytes_to_unicode().items()}
        self.added = set(tok.get_added_vocab())

    def __call__(self, ids: list[int]):
        toks = self.tok.convert_ids_to_tokens(ids)
        parts = [t.encode() if t in self.added else bytes(self.dec[c] for c in t) for t in toks]
        starts = np.cumsum([0] + [len(p) for p in parts[:-1]])
        full = b"".join(parts)
        return full, starts, starts + np.array([len(p) for p in parts])


def dom_token_map(full: bytes, starts, ends, dom_lines, protected):
    """-> line id per token (-1 = not DOM), prunable flag per token, index of first tail token."""
    n = len(starts)
    line_of = np.full(n, -1, np.int64)
    prunable = np.zeros(n, bool)
    h = full.find(DOM_HEAD)
    assert h >= 0 and full.find(DOM_HEAD, h + 1) < 0
    cursor = h + len(DOM_HEAD)
    for li, s in enumerate(dom_lines):
        b = s.encode()
        at = full.find(b, cursor)
        assert at == cursor, (li, s[:60])
        end = at + len(b) + (1 if li < len(dom_lines) - 1 else 0)     # line + its newline
        cut = at + b.index(b">") + 1 if protected[li] else at        # protected: keep "[bid] <tag ...>"
        tk = (starts >= at) & (starts < end)
        line_of[tk] = li
        prunable[tk & (starts >= cut)] = True
        cursor = end
    t = full.rfind(TAIL_HEAD)
    assert t > cursor
    tail0 = int(np.searchsorted(starts, t, side="left"))
    if starts[tail0] > t:
        tail0 -= 1
    return line_of, prunable, tail0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--schedules", nargs="+",
                    default=["pdrop=9:0.5,18:0.25,27:0.125", "early=2:0.5,9:0.25,18:0.125"],
                    help="name=L:keep,... cumulative keep fraction of prunable tokens before layer L")
    ap.add_argument("--min-text-px", type=float, default=10.0)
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
    schedules = dict((x.split("=")[0], parse_schedule(x.split("=")[1])) for x in args.schedules)
    conds = ["generic_current"] + [f"prog_{sn}_{sc}_{po}" for sn in schedules for sc, po in VARIANTS]

    def run_dir(b):
        return Path(args.out_root) / proto["logging"]["dir"].removeprefix("results/").format(
            benchmark=BENCH, baseline=b, model=model_id, run_idx=args.run)

    for b in conds:
        if run_dir(b).exists() and any(run_dir(b).iterdir()):
            raise SystemExit(f"{run_dir(b)} exists; refusing to overwrite")
    files = P.split_files(dev["split"])
    tasks = P.sample_tasks(files, dev["n_tasks"], dev["sample_seed"])
    assert tasks == src_cfg["tasks"]
    pdir = Path(args.out_root) / BENCH / "_progressive" / f"run{args.run}"
    pdir.mkdir(parents=True, exist_ok=True)

    pr = Qwen3VLPruner(models[model_id]["hf_id"])
    tok = pr.processor.tokenizer
    offs = ByteOffsets(tok)
    hw = {"gpu_model": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "schedules": schedules, "variants": VARIANTS,
           "judge_params_from": str(src_cfg_path.relative_to(REPO)), "judge_params": params.__dict__,
           "source_args": a, "model_snapshot": os.environ.get("MODEL_REV"), "dev_subset": dev, "viewport": vp,
           "decoding": dec, "hardware": hw, "tasks": tasks,
           "query_side": "system, task, previous actions, candidate list, question/template, "
                         "[bid] <tag attrs> prefix of protected DOM lines"}
    writers = {}
    for b in conds:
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
        full_h = Image.open(io.BytesIO(row["screenshot"]["bytes"])).size[1]
        top = 0
        if a["crop"] == "target" and bbox:
            x, y, w, h = (float(v) for v in bbox.split(","))
            top = int(min(max(y + h / 2 - vp["height"] / 2, 0), max(full_h - vp["height"], 0)))
        W, H = image.size
        owners: list = []
        elements, dom_lines = R.viewport_elements(row, tree, top, W, H, a["dom_max_chars"], owners)
        env_ms = (time.perf_counter() - t0) * 1000

        enc = pr.encode(pr.prepare(R.build_messages(row, descs, dom_lines, image)))
        gh, gw = enc.grid_hw
        Nv = enc.visual_pos.numel()
        J = O.judge(np.asarray(image), elements, gh, gw, params)
        ptype = O.page_type(elements, W * H, a["img_area_frac"], a["min_table_cells"], a["min_form_fields"])
        ids = enc.input_ids[0].tolist()
        full, starts, ends = offs(ids)
        assert full.decode("utf-8", "replace") == tok.decode(ids, skip_special_tokens=False), "byte offsets"
        protected = [T.is_protected(e, cand_bids) for e in owners]
        line_of, dom_prun, tail0 = dom_token_map(full, starts, ends, dom_lines, protected)
        S = len(ids)
        vis = enc.visual_pos.cpu().numpy()
        prun_mask = dom_prun.copy()
        prun_mask[vis] = True
        prunable = np.flatnonzero(prun_mask)
        group = np.where(np.isin(prunable, vis), 0, 1)
        tail_rows = S - tail0
        lines_meta = [T.Line(e, s_, int((line_of == i).sum())) for i, (e, s_) in enumerate(zip(owners, dom_lines))]
        red = set(T.redundant_lines(lines_meta, params, cand_bids, W, H, args.min_text_px))

        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        saved = {}
        for b in conds:
            if b == "generic_current":
                res = pr.generate(enc, max_new_tokens=dec["max_new_tokens"])
                res["alive"] = []
                drop_desc = None
            else:
                _, sn, sc, po = b.split("_")
                seed = int.from_bytes(row["action_uid"].encode()[:8].ljust(8, b"0"), "little")
                res = pr.generate_progressive(enc, torch.as_tensor(prunable), torch.as_tensor(group),
                                              schedules[sn], score=sc, pool=po, tail_rows=tail_rows,
                                              seed=seed, max_new_tokens=dec["max_new_tokens"])
                saved[b] = np.stack(res["alive"]) if res["alive"] else np.zeros((0, len(prunable)), bool)
                drop_desc = schedules[sn]
            letter, op, val = P.parse(res["text"])
            chosen = cands[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cands)] else None
            pred_str = P.op_string(op, val)
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            last_alive = res["alive"][-1] if res["alive"] else np.ones(len(prunable), bool)
            rec = {
                "episode_id": row["annotation_id"], "benchmark": BENCH, "task_id": row["annotation_id"],
                "seed": dev["sample_seed"], "baseline": b, "model": model_id, "run_idx": args.run,
                "step": int(row["target_action_index"]), "action_uid": row["action_uid"], "mode": "na",
                "tok_protected": None, "tok_memory": None,
                "tok_current_text": S - Nv, "tok_current_visual": Nv,      # entering layer 0 (nothing dropped yet)
                "tok_generated": res["n_generated"], "tok_prompt_total": S,
                "cache_len_before": None, "cache_len_after": None, "evicted_tokens": None,
                "dropped_observations": None,
                "ttft_ms": enc.encoder_ms + res["prefill_ms"], "prefill_ms": res["prefill_ms"],
                "decode_ms": res["decode_ms"], "encoder_ms": enc.encoder_ms, "compression_ms": 0.0,
                "env_ms": env_ms, "step_total_ms": enc.encoder_ms + res["prefill_ms"] + res["decode_ms"],
                "prefill_flops_est": None, "decode_flops_est": None,
                "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "action": res["text"], "action_valid": chosen is not None and op is not None, "error": None,
                "obs_snapshot_path": os.path.relpath(pdir / f"{row['action_uid']}.npz", REPO),
                "n_candidates": len(cands), "gold_op": gold_str, "pred_op": pred_str, "element_correct": ele_ok,
                "op_f1": P.token_f1(pred_str, gold_str),
                "step_success": ele_ok and P.norm(pred_str) == P.norm(gold_str),
                "website": row["website"], "domain": row["domain"],
                "schedule": drop_desc, "n_prunable_image": int((group == 0).sum()),
                "n_prunable_dom": int((group == 1).sum()), "n_query_side": S - len(prunable),
                "n_kept_last_stage": res["n_prompt_kept"],
                "kept_image_last": int((last_alive & (group == 0)).sum()),
                "kept_dom_last": int((last_alive & (group == 1)).sum()),
                "page_type": ptype, "grid_hw": [gh, gw], "tail_rows": tail_rows,
            }
            writers[b].write(json.dumps(rec, ensure_ascii=False) + "\n")

        gbox = None
        if bbox:
            x, y, w, h = (float(v) for v in bbox.split(","))
            gbox = [x, y - top, w, h]
        meta = {"task": row["confirmed_task"], "prev": row["action_reprs"][: int(row["target_action_index"])],
                "dom_lines": dom_lines, "line_bid": [e.bid for e in owners], "line_tag": [e.tag for e in owners],
                "line_protected": protected, "line_redundant": sorted(red),
                "line_gold": [e.bid in pos_ids for e in owners], "gold_bbox": gbox, "page_type": ptype,
                "website": row["website"], "gold_op": gold_str}
        np.savez_compressed(pdir / f"{row['action_uid']}.npz", prunable=prunable, group=group,
                            line_of=line_of[prunable], visual_pos=vis, category=J.category, grid_hw=np.array([gh, gw]),
                            top=top, meta=json.dumps(meta, ensure_ascii=False),
                            **{f"alive__{k}": v for k, v in saved.items()})
        for f in writers.values():
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] S={S} prunable img={int((group == 0).sum())} dom={int((group == 1).sum())} "
                  f"query={S - len(prunable)} tail={tail_rows}", flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in writers.values():
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
