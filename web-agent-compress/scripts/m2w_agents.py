"""MM-Mind2Web dev_subset: published web-agent observation pipelines, training-free, in the vpdom setting.
Result id: `mm_mind2web_dev_vpdom_agents`. Same 402 steps, the same 50 candidates (gold + random negatives, seeded),
the same 1280x720 target crop, the same viewport DOM, and the same Qwen3-VL-8B for every LLM call.

Conditions (details and sources: src/wac/input/web_agents.py, docs/EXPERIMENTS.md §3.8)
  generic_current    reference: our grounding prompt (screenshot + viewport DOM + 50 candidates)
  random_cand20      control: 20 random candidates, rest unchanged
  mindact_rank20     MindAct DeBERTa candidate ranker -> top-20 candidates, rest unchanged
  mindact_mc         original MindAct LLM inference: text-only cleaned-HTML context, 3-shot prompt,
                     5 candidates + "None of the above" per call, tournament until one is left
  seeact_choice      SeeAct offline text-choice: turn 0 free-form action generation from the screenshot, turn 1
                     multi-choice over y-sorted batches 16/16/17 (+ "None" option); first non-None batch answer
  focus_dom          FocusAgent line retriever over the numbered viewport DOM -> kept lines + "... pruned N lines ..."
  lcow_selfctx_dom   LCoW self-contextualization prompt -> <extraction> replaces the viewport DOM
Every extra LLM / ranker call is included in step_total_ms (fair-comparison rule 5).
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

import lxml.etree  # noqa: E402

import m2w_inner as I  # noqa: E402
import m2w_patchdrop as R  # noqa: E402
import m2w_pilot as P  # noqa: E402
from wac.backends.qwen3vl_prune import Qwen3VLPruner  # noqa: E402
from wac.input import web_agents as WA  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom_agents"
CONDS = ["generic_current", "random_cand20", "mindact_rank20", "mindact_mc", "seeact_choice", "focus_dom",
         "lcow_selfctx_dom"]
RANKER = ("/data/hf/hub/models--osunlp--MindAct_CandidateGeneration_deberta-v3-base/snapshots/"
          "92d3ddcb079b1749015d72293c82d640b0b9a1da")


def ground_messages(row, descs, dom_block: str, image):
    prev = row["action_reprs"][: int(row["target_action_index"])]
    prev_txt = "\n".join(prev) if prev else "None"
    opts = "\n".join(f"{P.LETTERS[i]}. {d}" for i, d in enumerate(descs))
    text = (f"Task: {row['confirmed_task']}\n\nPrevious actions:\n{prev_txt}\n\n"
            f"Visible page elements (viewport DOM):\n{dom_block}\n\nCandidate elements:\n{opts}\n\nWhat is the next action?")
    return [{"role": "system", "content": [{"type": "text", "text": P.SYSTEM}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--top-k", type=int, default=20, help="candidates kept by the MindAct ranker / random control")
    ap.add_argument("--ranker", default=RANKER)
    ap.add_argument("--seeact-gen-tokens", type=int, default=512)
    ap.add_argument("--seeact-ref-tokens", type=int, default=256)
    ap.add_argument("--mindact-tokens", type=int, default=50, help="Mind2Web evaluate_dataset_llm max_new_tokens")
    ap.add_argument("--retriever-tokens", type=int, default=1024, help="FocusAgent / LCoW generation cap")
    ap.add_argument("--conds", nargs="*", default=CONDS)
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
    conds = args.conds

    def run_dir(b):
        return Path(args.out_root) / proto["logging"]["dir"].removeprefix("results/").format(
            benchmark=BENCH, baseline=b, model=model_id, run_idx=args.run)

    for b in conds:
        if run_dir(b).exists() and any(run_dir(b).iterdir()):
            raise SystemExit(f"{run_dir(b)} exists; refusing to overwrite")
    files = P.split_files(dev["split"])
    tasks = P.sample_tasks(files, dev["n_tasks"], dev["sample_seed"])
    assert tasks == src_cfg["tasks"]
    pr = Qwen3VLPruner(models[model_id]["hf_id"])
    ranker = WA.MindActRanker(args.ranker, pr.device)
    hw = {"gpu_model": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "source_args": a, "model_snapshot": os.environ.get("MODEL_REV"), "dev_subset": dev,
           "viewport": vp, "decoding": dec, "hardware": hw, "tasks": tasks}
    writers = {}
    for b in conds:
        run_dir(b).mkdir(parents=True, exist_ok=True)
        (run_dir(b) / "run_config.json").write_text(json.dumps({**cfg, "baseline": b}, indent=2, default=str))
        writers[b] = (run_dir(b) / "steps.jsonl").open("w")
    aux_f = (Path(args.out_root) / BENCH / "agents_aux.jsonl").open("w")

    def call(msgs, max_new):
        """One LLM call -> dict(text, n_in, n_gen, enc_ms, prefill_ms, decode_ms, n_vis)."""
        enc = pr.encode(pr.prepare(msgs))
        r = pr.generate_ops(enc, max_new_tokens=max_new)
        return {"text": r["text"], "n_in": r["n_prompt_embed"], "n_gen": r["n_generated"], "enc_ms": enc.encoder_ms,
                "prefill_ms": r["prefill_ms"], "decode_ms": r["decode_ms"], "n_vis": enc.visual_pos.numel()}

    n = 0
    for row in P.iter_steps(files, set(tasks)):
        t0 = time.perf_counter()
        pos_c = [json.loads(c) for c in row["pos_candidates"]]
        neg = [json.loads(c) for c in row["neg_candidates"]]
        rng = random.Random(f"{dev['sample_seed']}:{row['action_uid']}")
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
        W_, H_ = image.size
        owners: list = []
        _, dom_lines = R.viewport_elements(row, tree, top, W_, H_, a["dom_max_chars"], owners)
        env_ms = (time.perf_counter() - t0) * 1000
        prev = row["action_reprs"][: int(row["target_action_index"])]
        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        gold_dom = [i for i, e in enumerate(owners) if e.bid in pos_ids]
        aux = {"action_uid": row["action_uid"]}
        results = {}

        def grounded(cidx, dom_block, pre_ms=0.0, pre_calls=(), extra=None):
            c = call(ground_messages(row, [descs[i] for i in cidx], dom_block, image), dec["max_new_tokens"])
            letter, op, val = P.parse(c["text"])
            cl = [cands[i] for i in cidx]
            chosen = cl[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cl)] else None
            return {"calls": list(pre_calls) + [c], "final": c, "chosen": chosen, "op": op, "val": val,
                    "n_cands": len(cl), "gold_in": any(x["backend_node_id"] in pos_ids for x in cl),
                    "pre_ms": pre_ms, "extra": extra or {}}

        full_dom = "\n".join(dom_lines)
        allc = list(range(len(cands)))
        if "generic_current" in conds:
            results["generic_current"] = grounded(allc, full_dom)
        if "random_cand20" in conds:
            rnd = sorted(random.Random(f"p4w-random:{row['action_uid']}").sample(allc, min(args.top_k, len(cands))))
            results["random_cand20"] = grounded(rnd, full_dom)
        # ---- MindAct ranker
        if {"mindact_rank20", "mindact_mc"} & set(conds):
            torch.cuda.synchronize(); t_ = time.perf_counter()
            try:
                etree_ = lxml.etree.fromstring(row["cleaned_html"])
                reprs = [WA.format_candidate(etree_, c) for c in cands]
            except Exception as ex:  # noqa: BLE001
                reprs = [d for d in descs]
                aux["ranker_repr_error"] = repr(ex)[:200]
            scores = ranker.score(reprs, WA.mindact_query(row["confirmed_task"], prev))
            torch.cuda.synchronize(); rank_ms = (time.perf_counter() - t_) * 1000
            top = sorted(sorted(allc, key=lambda i: -scores[i])[: args.top_k])
            aux.update(ranker_scores=scores, ranker_top=top, ranker_ms=rank_ms,
                       ranker_gold_recall=any(cands[i]["backend_node_id"] in pos_ids for i in top))
            if "mindact_rank20" in conds:
                results["mindact_rank20"] = grounded(top, full_dom, pre_ms=rank_ms)
        # ---- MindAct multi-choice tournament (metric.py::evaluate_dataset_llm)
        if "mindact_mc" in conds:
            ids = [c["backend_node_id"] for c in cands]
            calls, final_pred, trace = [], None, []
            while len(ids) > 1:
                group, ids = ids[:5], ids[5:]
                try:
                    ctx, seq_in, choices = WA.format_input_multichoice(row["cleaned_html"], row["confirmed_task"],
                                                                       prev, group)
                except Exception as ex:  # noqa: BLE001
                    trace.append({"group": group, "error": repr(ex)[:200]})
                    continue
                c = call(WA.mindact_llm_messages(ctx, seq_in), args.mindact_tokens)
                calls.append(c)
                opt, op, val = WA.mindact_parse(c["text"])
                trace.append({"group": group, "out": c["text"]})
                if opt != "A":
                    k = ord(opt) - ord("B")
                    if k < len(choices):
                        ids.append(choices[k][0])
                        final_pred = (choices[k][0], op, val)
                    else:
                        final_pred = None
            chosen = next((c for c in cands if final_pred and c["backend_node_id"] == final_pred[0]), None) \
                if (ids and final_pred) else None
            aux["mindact_mc_trace"] = trace
            results["mindact_mc"] = {"calls": calls, "final": calls[-1] if calls else None, "chosen": chosen,
                                     "op": final_pred[1] if chosen else None, "val": final_pred[2] if chosen else "",
                                     "n_cands": len(cands), "gold_in": any(c["backend_node_id"] in pos_ids for c in cands),
                                     "pre_ms": 0.0, "extra": {"n_calls": len(calls)}}
        # ---- SeeAct text choice
        if "seeact_choice" in conds:
            sys_m = {"role": "system", "content": [{"type": "text", "text": WA.SEEACT_SYS}]}
            q = {"role": "user", "content": [{"type": "text", "text": WA.seeact_query(row["confirmed_task"], prev)},
                                             {"type": "image", "image": image}]}
            g0 = call([sys_m, q], args.seeact_gen_tokens)
            calls, chosen, op, val, outs = [g0], None, None, "", []
            ys = []
            for i, c in enumerate(cands):
                bb = json.loads(c["attributes"]).get("bounding_box_rect")
                ys.append((i, float(bb.split(",")[1]) if bb else float("inf")))
            for batch in WA.seeact_batches(ys):
                ref, none = WA.seeact_referring([descs[i] for i in batch])
                c1 = call([sys_m, q, {"role": "assistant", "content": [{"type": "text", "text": "\n\n" + g0["text"]}]},
                           {"role": "user", "content": [{"type": "text", "text": ref}]}], args.seeact_ref_tokens)
                calls.append(c1)
                letter, op_, val_ = P.parse(c1["text"])
                outs.append(c1["text"])
                names = [WA.seeact_option_name(j) for j in range(len(batch))]
                if letter in names:
                    chosen, op, val = cands[batch[names.index(letter)]], op_, ("" if val_ == "None" else val_)
                    break
            aux.update(seeact_generation=g0["text"], seeact_referring=outs)
            results["seeact_choice"] = {"calls": calls, "final": calls[-1], "chosen": chosen, "op": op, "val": val,
                                        "n_cands": len(cands), "gold_in": any(c["backend_node_id"] in pos_ids for c in cands),
                                        "pre_ms": 0.0, "extra": {"n_calls": len(calls)}}
        # ---- FocusAgent line retriever
        if "focus_dom" in conds:
            r = call(WA.focus_messages(row["confirmed_task"], full_dom), args.retriever_tokens)
            keep = WA.focus_keep(r["text"])
            block = "\n".join(WA.focus_remove_lines(dom_lines, keep)) if keep else full_dom
            kept = set(keep or range(1, len(dom_lines) + 1))
            aux.update(focus_out=r["text"], focus_parse_ok=keep is not None,
                       focus_kept_frac=len([i for i in range(1, len(dom_lines) + 1) if i in kept]) / max(1, len(dom_lines)),
                       focus_gold_kept=[(i + 1) in kept for i in gold_dom])
            results["focus_dom"] = grounded(allc, block, pre_calls=[r])
        # ---- LCoW self-contextualization
        if "lcow_selfctx_dom" in conds:
            r = call(WA.lcow_messages(row["website"], row["confirmed_task"], "\n".join(prev) if prev else "None",
                                      full_dom), args.retriever_tokens)
            ext = WA.lcow_extraction(r["text"])
            aux.update(lcow_out=r["text"], lcow_parse_ok=ext is not None,
                       lcow_gold_kept=[owners[i].bid in (ext or full_dom) for i in gold_dom])
            results["lcow_selfctx_dom"] = grounded(allc, ext if ext else full_dom, pre_calls=[r])

        for b in conds:
            res = results[b]
            calls = res["calls"]
            fin = res["final"] or {"n_in": 0, "n_gen": 0, "enc_ms": 0, "prefill_ms": 0, "decode_ms": 0, "n_vis": 0,
                                   "text": ""}
            pre = calls[:-1] if b in ("generic_current", "random_cand20", "mindact_rank20", "focus_dom",
                                       "lcow_selfctx_dom") else calls
            comp_ms = res["pre_ms"] + sum(c["enc_ms"] + c["prefill_ms"] + c["decode_ms"] for c in pre)
            if pre is calls:  # mindact_mc / seeact: every call is part of the agent; no separate grounding call
                fin_ms = 0.0
            else:
                fin_ms = fin["enc_ms"] + fin["prefill_ms"] + fin["decode_ms"]
            chosen, op = res["chosen"], res["op"]
            pred_str = P.op_string(op, res["val"])
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            rec = {
                "episode_id": row["annotation_id"], "benchmark": BENCH, "task_id": row["annotation_id"],
                "seed": dev["sample_seed"], "baseline": b, "model": model_id, "run_idx": args.run,
                "step": int(row["target_action_index"]), "action_uid": row["action_uid"], "mode": "na",
                "tok_protected": None, "tok_memory": None,
                "tok_current_text": fin["n_in"] - fin["n_vis"], "tok_current_visual": fin["n_vis"],
                "tok_generated": fin["n_gen"], "tok_prompt_total": fin["n_in"],
                "cache_len_before": None, "cache_len_after": None, "evicted_tokens": None,
                "dropped_observations": None,
                "ttft_ms": None if pre is calls else comp_ms + fin["enc_ms"] + fin["prefill_ms"],
                "prefill_ms": fin["prefill_ms"], "decode_ms": fin["decode_ms"], "encoder_ms": fin["enc_ms"],
                "compression_ms": comp_ms, "env_ms": env_ms, "step_total_ms": comp_ms + fin_ms,
                "prefill_flops_est": None, "decode_flops_est": None,
                "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "action": fin["text"], "action_valid": chosen is not None and op is not None, "error": None,
                "obs_snapshot_path": None,
                "n_candidates": res["n_cands"], "gold_op": gold_str, "pred_op": pred_str, "element_correct": ele_ok,
                "op_f1": P.token_f1(pred_str, gold_str),
                "step_success": ele_ok and P.norm(pred_str) == P.norm(gold_str),
                "website": row["website"], "domain": row["domain"], "gold_in_candidates": res["gold_in"],
                "n_llm_calls": len(calls), "tok_in_all_calls": sum(c["n_in"] for c in calls),
                "tok_gen_all_calls": sum(c["n_gen"] for c in calls),
            }
            writers[b].write(json.dumps(rec, ensure_ascii=False) + "\n")
        aux_f.write(json.dumps(aux, ensure_ascii=False) + "\n")
        for f in list(writers.values()) + [aux_f]:
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] " + " ".join(f"{b}={results[b]['chosen'] is not None and results[b]['chosen']['backend_node_id'] in pos_ids:d}"
                                        for b in conds), flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in list(writers.values()) + [aux_f]:
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
