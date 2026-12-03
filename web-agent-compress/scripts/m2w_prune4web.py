"""MM-Mind2Web dev_subset: Prune4Web (training-free, zero-shot) in the vpdom setting. Result id:
`mm_mind2web_dev_vpdom_p4w`. Same tasks / candidates / crop / viewport DOM / grounding prompt as the other
vpdom runs; the same Qwen3-VL-8B plays all three Prune4Web roles.

Per step (shared by all p4w conditions):
  planner  zero-shot planner prompt (paper Table 10) + task + previous actions + screenshot -> JSON sub-task
  filter   zero-shot filter prompt (Table 12) + planner output -> keyword_weights
  scoring  src/wac/input/prune4web.py (Algorithm 1) over the 50 candidates and over the viewport DOM lines
Conditions:
  generic_current   reference (50 candidates, full viewport DOM)
  p4w_cand20        candidate list -> top-N (paper default N=20) by score; DOM unchanged
  p4w_cand20_dom20  + viewport DOM -> lines of the top-N scored DOM elements (document order)
  p4w_full          p4w_cand20_dom20 + the planner sub-task in the grounding prompt (paper grounder input)
  random_cand20     control: N random candidates (seeded), DOM unchanged
Planner + filter generation time is counted as compression_ms (fair-comparison rule 5).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from lxml import html as lxml_html
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
Image.MAX_IMAGE_PIXELS = None

import m2w_inner as I  # noqa: E402
import m2w_patchdrop as R  # noqa: E402
import m2w_pilot as P  # noqa: E402
from wac.backends.qwen3vl_prune import Qwen3VLPruner  # noqa: E402
from wac.input import prune4web as W  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_p4w"
CONDS = ["generic_current", "p4w_cand20", "p4w_cand20_dom20", "p4w_full", "random_cand20"]


def ground_messages(row, descs, dom_lines, image, subtask=None):
    prev = row["action_reprs"][: int(row["target_action_index"])]
    prev_txt = "\n".join(prev) if prev else "None"
    opts = "\n".join(f"{P.LETTERS[i]}. {d}" for i, d in enumerate(descs))
    sub = f"Planner sub-task: {subtask}\n\n" if subtask else ""
    text = (f"Task: {row['confirmed_task']}\n\nPrevious actions:\n{prev_txt}\n\n{sub}"
            f"Visible page elements (viewport DOM):\n" + "\n".join(dom_lines) +
            f"\n\nCandidate elements:\n{opts}\n\nWhat is the next action?")
    return [{"role": "system", "content": [{"type": "text", "text": P.SYSTEM}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--top-n", type=int, default=20, help="paper Section 3.2: N defaults to 20")
    ap.add_argument("--aux-max-new-tokens", type=int, default=512, help="planner / filter generation cap")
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
    hw = {"gpu_model": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "source_args": a, "model_snapshot": os.environ.get("MODEL_REV"), "dev_subset": dev,
           "viewport": vp, "decoding": dec, "hardware": hw, "tasks": tasks,
           "p4w": {"alpha": W.ALPHA, "beta": W.BETA, "theta": W.THETA, "trusted": W.TRUSTED_ATTRS,
                   "other": W.OTHER_ATTRS}}
    writers = {}
    for b in CONDS:
        run_dir(b).mkdir(parents=True, exist_ok=True)
        (run_dir(b) / "run_config.json").write_text(json.dumps({**cfg, "baseline": b}, indent=2, default=str))
        writers[b] = (run_dir(b) / "steps.jsonl").open("w")
    aux_f = (Path(args.out_root) / BENCH / "p4w_aux.jsonl")
    aux_f = aux_f.open("w")

    def gen(msgs, max_new):
        enc_ = pr.encode(pr.prepare(msgs))
        r_ = pr.generate_ops(enc_, max_new_tokens=max_new)
        return r_["text"], enc_.input_ids.shape[1], r_["n_generated"]

    n = 0
    for row in P.iter_steps(files, set(tasks)):
        t0 = time.perf_counter()
        pos_c = [json.loads(c) for c in row["pos_candidates"]]
        neg = [json.loads(c) for c in row["neg_candidates"]]
        rng = random.Random(f"{dev['sample_seed']}:{row['action_uid']}")
        cands = pos_c + rng.sample(neg, min(max(a["n_candidates"] - len(pos_c), 0), len(neg)))
        rng.shuffle(cands)
        pos_ids = {c["backend_node_id"] for c in pos_c}
        attrs_by = {c["backend_node_id"]: json.loads(c["attributes"]) for c in pos_c + neg}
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
        W_, H_ = image.size
        owners: list = []
        _, dom_lines = R.viewport_elements(row, tree, top, W_, H_, a["dom_max_chars"], owners)
        env_ms = (time.perf_counter() - t0) * 1000

        # ---- Prune4Web planner -> filter -> scoring (shared by the p4w conditions)
        torch.cuda.synchronize(); t_ = time.perf_counter()
        prev = row["action_reprs"][: int(row["target_action_index"])]
        prev_txt = "\n".join(prev) if prev else "None"
        plan_msgs = [{"role": "system", "content": [{"type": "text", "text": W.PLANNER_SYSTEM}]},
                     {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text":
                      f"Task: {row['confirmed_task']}\n\nHistory (previous actions):\n{prev_txt}"}]}]
        plan_txt, plan_in, plan_gen = gen(plan_msgs, args.aux_max_new_tokens)
        plan = W.parse_json(plan_txt) or {}
        steps_ = plan.get("next_steps") or []
        subtask = (steps_[0] if isinstance(steps_, list) and steps_ else str(steps_)) or plan_txt.strip()[:300]
        filt_msgs = [{"role": "system", "content": [{"type": "text", "text": W.FILTER_SYSTEM}]},
                     {"role": "user", "content": [{"type": "text", "text": plan_txt.strip()}]}]
        filt_txt, filt_in, filt_gen = gen(filt_msgs, args.aux_max_new_tokens)
        kw = W.parse_keywords(filt_txt)
        cand_text = [" ".join(" ".join(tree.xpath(f'//*[@backend_node_id="{c["backend_node_id"]}"]')[0].itertext())
                              .split()) if tree is not None and tree.xpath(
                         f'//*[@backend_node_id="{c["backend_node_id"]}"]') else "" for c in cands]
        cs = [W.score(W.element_fields(c["tag"], t, attrs_by[c["backend_node_id"]]), kw)
              for c, t in zip(cands, cand_text)]
        keep_c = W.top_n(cs, args.top_n)
        ds = [W.score(W.element_fields(e.tag, e.text, attrs_by.get(e.bid, {})), kw) for e in owners]
        keep_d = W.top_n(ds, args.top_n)
        torch.cuda.synchronize(); p4w_ms = (time.perf_counter() - t_) * 1000
        rnd_c = sorted(random.Random(f"p4w-random:{row['action_uid']}").sample(range(len(cands)),
                                                                                 min(args.top_n, len(cands))))
        gold_in = lambda keep: any(cands[i]["backend_node_id"] in pos_ids for i in keep)
        gold_dom = [i for i, e in enumerate(owners) if e.bid in pos_ids]
        aux_f.write(json.dumps({"action_uid": row["action_uid"], "plan": plan_txt, "subtask": subtask,
                                "filter": filt_txt, "keyword_weights": kw, "plan_ok": bool(plan),
                                "kw_ok": bool(kw), "cand_scores": cs, "keep_cand": keep_c,
                                "gold_cand_recall": gold_in(keep_c), "random_gold_recall": gold_in(rnd_c),
                                "gold_dom_lines": gold_dom, "gold_dom_kept": [i in keep_d for i in gold_dom],
                                "plan_tokens_in": plan_in, "plan_tokens_gen": plan_gen,
                                "filter_tokens_in": filt_in, "filter_tokens_gen": filt_gen, "p4w_ms": p4w_ms},
                               ensure_ascii=False) + "\n")

        plans = {
            "generic_current": (list(range(len(cands))), dom_lines, None, 0.0),
            "p4w_cand20": (keep_c, dom_lines, None, p4w_ms),
            "p4w_cand20_dom20": (keep_c, [dom_lines[i] for i in keep_d], None, p4w_ms),
            "p4w_full": (keep_c, [dom_lines[i] for i in keep_d], subtask, p4w_ms),
            "random_cand20": (rnd_c, dom_lines, None, 0.0),
        }
        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        for b in CONDS:
            ci, dl, sub, cms = plans[b]
            cl = [cands[i] for i in ci]
            enc = pr.encode(pr.prepare(ground_messages(row, [descs[i] for i in ci], dl, image, sub)))
            res = pr.generate_ops(enc, max_new_tokens=dec["max_new_tokens"])
            letter, op, val = P.parse(res["text"])
            chosen = cl[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cl)] else None
            pred_str = P.op_string(op, val)
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            Nv = enc.visual_pos.numel()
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
                "n_candidates": len(cl), "gold_op": gold_str, "pred_op": pred_str, "element_correct": ele_ok,
                "op_f1": P.token_f1(pred_str, gold_str),
                "step_success": ele_ok and P.norm(pred_str) == P.norm(gold_str),
                "website": row["website"], "domain": row["domain"],
                "gold_in_candidates": any(c["backend_node_id"] in pos_ids for c in cl),
                "n_dom_lines": len(dl), "n_dom_lines_original": len(dom_lines),
                "aux_tokens_in": (plan_in + filt_in) if cms else 0,
                "aux_tokens_gen": (plan_gen + filt_gen) if cms else 0,
            }
            writers[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
        for f in list(writers.values()) + [aux_f]:
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] kw={len(kw)} recall={gold_in(keep_c)} p4w_ms={p4w_ms:.0f}", flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in list(writers.values()) + [aux_f]:
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
