"""MM-Mind2Web dev_subset: DOM/screenshot overlap patch-drop ablation (T12 screenshot part + T13).

Offline, teacher forcing, multiple-choice grounding (same task format as scripts/m2w_pilot.py), but the
text channel additionally contains a serialized *viewport DOM* (text-leaf elements inside the crop), so
that "the same information is in both channels" can actually happen. Benchmark id in logs:
`mm_mind2web_dev_vpdom` (different prompt from the vLLM pilot `mm_mind2web_dev`; not comparable).

Per step the vision encoder runs once; every condition reuses its output:
  generic_current            screenshot + DOM, nothing dropped (HF reference)
  axtree_only                DOM only (no screenshot)
  dedup_overlap@r            drop r * |overlap cells| (input_routing.yaml rule), embedding stage
  dedup_random@r             same count, uniformly random
  dedup_synergy_first@r      same count, visual-only cells first (reverse condition)
  drop_stage_layer2/4@r      dedup_overlap mask applied before LLM layer 2 / 4
  fastv@r                    same count, lowest last-token attention at layer 1, dropped before layer 2
  guipruner_ssp_like@r       same count, flat background first keeping a uniform grid (paper re-impl.)

Mind2Web has no computed styles -> visual signal uses the light method (patch color distribution).
focused_element / last_action_target are not available offline and are logged as unsupported.
Thresholds not defined in configs are CLI args saved to run_config.json (pilot convention).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lxml import html as lxml_html
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
Image.MAX_IMAGE_PIXELS = None

import m2w_pilot as P  # noqa: E402  (reuses data loading, metrics, prompt pieces)
from wac.backends.qwen3vl_prune import Qwen3VLPruner  # noqa: E402
from wac.input import overlap as O  # noqa: E402

BENCH = "mm_mind2web_dev_vpdom"
DOM_ATTRS = ["role", "aria-label", "placeholder", "alt", "title", "value", "type"]


def norm_text(s: str) -> str:
    return " ".join(s.split())


def viewport_elements(row, tree, top: int, W: int, H: int, max_chars: int, owners: list | None = None):
    """Candidates (pos+neg carry bboxes) intersecting the crop -> Element list + serialized DOM lines.
    If `owners` is given, the Element behind each line is appended to it (same order as lines)."""
    cands = {}
    for c in [json.loads(x) for x in row["pos_candidates"]] + [json.loads(x) for x in row["neg_candidates"]]:
        a = json.loads(c["attributes"])
        bb = a.get("bounding_box_rect")
        if not bb:
            continue
        x, y, w, h = (float(v) for v in bb.split(","))
        y -= top
        if w <= 0 or h <= 0 or x >= W or y >= H or x + w <= 0 or y + h <= 0:
            continue
        cands[c["backend_node_id"]] = (c["tag"], (x, y, w, h), a)
    if tree is None:
        return [], []
    nodes = {n.get("backend_node_id"): n for n in tree.iter() if n.get("backend_node_id") in cands}
    texts = {b: norm_text(" ".join(n.itertext())) for b, n in nodes.items()}
    elements, lines = [], []
    for b, n in nodes.items():  # document order (tree.iter)
        tag, bbox, a = cands[b]
        text = texts[b] or norm_text(a.get("alt", "") or a.get("aria-label", ""))
        has_text_desc = any(d.get("backend_node_id") in nodes and texts.get(d.get("backend_node_id"))
                            for d in n.iterdescendants())
        leaf = bool(text) and not has_text_desc
        n_desc = sum(d.get("backend_node_id") in nodes for d in n.iterdescendants())
        in_link = tag == "a" or any(anc.tag == "a" for anc in n.iterancestors())
        e = O.Element(b, tag, bbox, text, a.get("role", ""), is_text_leaf=leaf, n_desc=n_desc, in_link=in_link)
        if leaf or tag in ("img", "input", "select", "textarea", "button"):
            shown = text[:max_chars]
            e.text_in_dom = bool(text) and len(text) <= max_chars
            kv = " ".join(f'{k}="{str(a[k])[:40]}"' for k in DOM_ATTRS if a.get(k))
            lines.append(f"[{b}] <{tag}{' ' + kv if kv else ''}> {shown}{'…' if len(text) > max_chars else ''}")
            if owners is not None:
                owners.append(e)
        elements.append(e)
    return elements, lines


def build_messages(row, cands_desc, dom_lines, image):
    prev = row["action_reprs"][: int(row["target_action_index"])]
    prev_txt = "\n".join(prev) if prev else "None"
    opts = "\n".join(f"{P.LETTERS[i]}. {d}" for i, d in enumerate(cands_desc))
    text = (f"Task: {row['confirmed_task']}\n\nPrevious actions:\n{prev_txt}\n\n"
            f"Visible page elements (viewport DOM):\n" + "\n".join(dom_lines) +
            f"\n\nCandidate elements:\n{opts}\n\nWhat is the next action?")
    content = [{"type": "text", "text": text}]
    if image is not None:
        content = [{"type": "image", "image": image}] + content
    return [{"role": "system", "content": [{"type": "text", "text": P.SYSTEM}]},
            {"role": "user", "content": content}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--n-candidates", type=int, default=50)
    ap.add_argument("--crop", choices=["target", "top"], default="target")
    ap.add_argument("--dom-max-chars", type=int, default=150, help="longer text is truncated -> content cond fails")
    ap.add_argument("--extra-ratios", type=float, nargs="*", default=[1.0],
                    help="added to baselines.yaml sweep; 1.0 = full input_routing rule")
    ap.add_argument("--sat-threshold", type=float, default=0.25)
    ap.add_argument("--val-threshold", type=float, default=0.2)
    ap.add_argument("--sat-frac", type=float, default=0.02)
    ap.add_argument("--mismatch-std", type=float, default=30.0)
    ap.add_argument("--icon-max-area", type=float, default=48 * 48)
    ap.add_argument("--background-std", type=float, default=6.0)
    ap.add_argument("--max-line-px", type=float, default=48.0)
    ap.add_argument("--char-aspect", type=float, default=0.6)
    ap.add_argument("--density-slack", type=float, default=3.0,
                    help="text-leaf bbox > slack * estimated text area => container, not a text element")
    ap.add_argument("--img-area-frac", type=float, default=0.3)
    ap.add_argument("--min-table-cells", type=int, default=8)
    ap.add_argument("--min-form-fields", type=int, default=3)
    ap.add_argument("--fastv-layer", type=int, default=None, help="default: baselines.yaml fastv.input.prune_layer")
    ap.add_argument("--limit-steps", type=int, default=None)
    ap.add_argument("--out-root", default=str(REPO / "results"))
    ap.add_argument("--mode", choices=["ratio", "budget"], default="ratio",
                    help="ratio: drop r * |overlap| (T13 count-matched); budget: drop r * |all visual tokens|")
    args = ap.parse_args()

    bench = P.load_yaml("benchmarks.yaml")
    bl = P.load_yaml("baselines.yaml")
    models = P.load_yaml("models.yaml")["models"]
    proto = P.load_yaml("protocol.yaml")
    routing = P.load_yaml("input_routing.yaml")
    model_id = args.model or bl["defaults"]["model"]
    hf_id = models[model_id]["hf_id"]
    dev = bench["benchmarks"]["mm_mind2web"]["dev_subset"]
    vp = bench["common"]["viewport"]
    dec = proto["decoding"]
    B = bl["baselines"]
    ratios = sorted(set(B["dedup_overlap"]["sweep"]["drop_ratio"]) | set(args.extra_ratios))
    L2, L4 = B["drop_stage_layer2"]["input"]["layer"], B["drop_stage_layer4"]["input"]["layer"]
    fastv_layer = args.fastv_layer or B["fastv"]["input"]["prune_layer"]
    area_thr = float(str(routing["screenshot"]["drop_patch_if_all"][0]["area_coverage_by_text_elements"])
                     .replace(">=", "").strip())
    keep = routing["screenshot"]["always_keep"]
    params = O.JudgeParams(
        area_coverage=area_thr,
        always_keep_tags=tuple(t for t in ("img", "svg", "canvas", "video") if t in keep),
        always_keep_roles=tuple(r for r, k in (("dialog", "modal"), ("alertdialog", "modal"),
                                               ("tooltip", "tooltip"), ("listbox", "open_dropdown"))
                                if k in keep),
        sat_threshold=args.sat_threshold, val_threshold=args.val_threshold, sat_frac=args.sat_frac,
        mismatch_std=args.mismatch_std, icon_max_area=args.icon_max_area, background_std=args.background_std,
        max_line_px=args.max_line_px, char_aspect=args.char_aspect, density_slack=args.density_slack)
    unsupported_keep = [k for k in keep if k in ("focused_element", "last_action_target")]

    params_link = O.JudgeParams(**{**params.__dict__, "link_color_in_dom": True})
    bench_out = BENCH if args.mode == "ratio" else BENCH + "_budget"
    BUDGET_METHODS = ["budget_ours", "budget_ours_linkaware", "budget_random", "budget_fastv", "budget_ssp_like"]
    if args.mode == "ratio":
        conds = [("generic_current", None), ("axtree_only", None)]
        for r in ratios:
            for b in ["dedup_overlap", "dedup_random", "dedup_synergy_first", "drop_stage_layer2",
                      "drop_stage_layer4", "fastv", "guipruner_ssp_like"]:
                conds.append((b, r))
    else:  # fixed budget over all visual tokens; ratios = baselines.yaml sweep only
        ratios = sorted(set(B["dedup_overlap"]["sweep"]["drop_ratio"]))
        conds = [("generic_current", None), ("dedup_overlap_linkaware", 1.0)]
        conds += [(b, r) for r in ratios for b in BUDGET_METHODS]

    def run_dir(b, r):
        name = b if r is None else f"{b}@drop_ratio={r}"
        return Path(args.out_root) / proto["logging"]["dir"].removeprefix("results/").format(
            benchmark=bench_out, baseline=name, model=model_id, run_idx=args.run)

    for b, r in conds:
        d = run_dir(b, r)
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} exists; refusing to overwrite")
    files = P.split_files(dev["split"])
    tasks = P.sample_tasks(files, dev["n_tasks"], dev["sample_seed"])
    jdir = Path(args.out_root) / bench_out / "_judgments" / f"run{args.run}"
    jdir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    pr = Qwen3VLPruner(hf_id)
    print(f"model loaded in {time.perf_counter() - t_load:.0f}s", flush=True)
    hw = {"gpu_model": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count(),
          "cuda": torch.version.cuda, "torch": torch.__version__,
          "transformers": __import__("transformers").__version__}
    cfg = {"args": vars(args), "hf_id": hf_id, "model_snapshot": os.environ.get("MODEL_REV"),
           "dev_subset": dev, "viewport": vp, "decoding": dec, "ratios": ratios, "judge_params": params.__dict__, "mode": args.mode,
           "unsupported_always_keep": unsupported_keep, "fastv_layer": fastv_layer, "layers": [L2, L4],
           "hardware": hw, "tasks": tasks}
    writers = {}
    for b, r in conds:
        d = run_dir(b, r)
        d.mkdir(parents=True, exist_ok=True)
        (d / "run_config.json").write_text(json.dumps({**cfg, "baseline": b, "drop_ratio": r}, indent=2,
                                                      ensure_ascii=False, default=str))
        writers[(b, r)] = (d / "steps.jsonl").open("w")

    n = 0
    for row in P.iter_steps(files, set(tasks)):
        t0 = time.perf_counter()
        pos = [json.loads(c) for c in row["pos_candidates"]]
        neg = [json.loads(c) for c in row["neg_candidates"]]
        rng = __import__("random").Random(f"{dev['sample_seed']}:{row['action_uid']}")
        k_neg = max(args.n_candidates - len(pos), 0)
        cands = pos + rng.sample(neg, min(k_neg, len(neg)))
        rng.shuffle(cands)
        pos_ids = {c["backend_node_id"] for c in pos}
        try:
            tree = lxml_html.fromstring(row["cleaned_html"])
        except Exception:
            tree = None
        descs = [P.describe(c, tree) for c in cands]
        bbox = json.loads(pos[0]["attributes"]).get("bounding_box_rect") if pos else None
        image = P.crop_image(row["screenshot"]["bytes"], bbox, vp["width"], vp["height"], args.crop)
        full_h = Image.open(__import__("io").BytesIO(row["screenshot"]["bytes"])).size[1]
        top = 0
        if args.crop == "target" and bbox:
            x, y, w, h = (float(v) for v in bbox.split(","))
            top = int(min(max(y + h / 2 - vp["height"] / 2, 0), max(full_h - vp["height"], 0)))
        W, H = image.size
        elements, dom_lines = viewport_elements(row, tree, top, W, H, args.dom_max_chars)
        env_ms = (time.perf_counter() - t0) * 1000

        enc = pr.encode(pr.prepare(build_messages(row, descs, dom_lines, image)))
        enc_txt = pr.encode(pr.prepare(build_messages(row, descs, dom_lines, None)))
        gh, gw = enc.grid_hw
        Nv = enc.visual_pos.numel()
        assert Nv == gh * gw, (Nv, gh, gw)

        tj = time.perf_counter()
        J = O.judge(np.asarray(image), elements, gh, gw, params)
        judge_ms = (time.perf_counter() - tj) * 1000
        ptype = O.page_type(elements, W * H, args.img_area_frac, args.min_table_cells, args.min_form_fields)
        extra = {}
        if args.mode == "budget":
            tj = time.perf_counter()
            JL = O.judge(np.asarray(image), elements, gh, gw, params_link)
            judge_link_ms = (time.perf_counter() - tj) * 1000
            extra["category_linkaware"] = JL.category.reshape(gh, gw)
        np.savez_compressed(jdir / f"{row['action_uid']}.npz", category=J.category.reshape(gh, gw),
                            coverage_dom=J.coverage_dom.reshape(gh, gw), top=top, page_type=ptype, **extra)

        gold = json.loads(row["operation"])
        gold_str = P.op_string(gold["op"], gold["value"])
        cache = {}

        def emit(b, r, res, n_drop_sel, compression_ms, drop_layer, reused=None):
            letter, op, val = P.parse(res["text"])
            chosen = cands[P.LETTERS.index(letter)] if letter in P.LETTERS[: len(cands)] else None
            pred_str = P.op_string(op, val)
            ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
            nv_total = Nv if b != "axtree_only" else 0
            nv_kept = nv_total - res["n_visual_dropped"]
            rec = {
                "episode_id": row["annotation_id"], "benchmark": bench_out, "task_id": row["annotation_id"],
                "seed": dev["sample_seed"], "baseline": b if r is None else f"{b}@drop_ratio={r}",
                "model": model_id, "run_idx": args.run, "step": int(row["target_action_index"]),
                "action_uid": row["action_uid"], "mode": "na",
                "tok_protected": None, "tok_memory": None,
                "tok_current_text": res["n_prompt_full"] - nv_total, "tok_current_visual": nv_kept,
                "tok_generated": res["n_generated"], "tok_prompt_total": res["n_prompt_full"] - res["n_visual_dropped"],
                "cache_len_before": None, "cache_len_after": None, "evicted_tokens": None,
                "dropped_observations": None,
                "ttft_ms": (enc.encoder_ms if nv_total else 0) + compression_ms + res["prefill_ms"],
                "prefill_ms": res["prefill_ms"], "decode_ms": res["decode_ms"],
                "encoder_ms": enc.encoder_ms if nv_total else 0.0, "compression_ms": compression_ms,
                "env_ms": env_ms,
                "step_total_ms": (enc.encoder_ms if nv_total else 0) + compression_ms + res["prefill_ms"]
                + res["decode_ms"],
                "prefill_flops_est": None, "decode_flops_est": None,
                "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
                "action": res["text"], "action_valid": chosen is not None and op is not None, "error": None,
                "obs_snapshot_path": os.path.relpath(jdir / f"{row['action_uid']}.npz", REPO),
                # mind2web metrics
                "n_candidates": len(cands), "gold_op": gold_str, "pred_op": pred_str, "element_correct": ele_ok,
                "op_f1": P.token_f1(pred_str, gold_str),
                "step_success": ele_ok and P.norm(pred_str) == P.norm(gold_str),
                "website": row["website"], "domain": row["domain"],
                # patch-drop extras
                "drop_ratio": r, "drop_layer": drop_layer, "n_visual_total": nv_total,
                "n_visual_dropped": res["n_visual_dropped"], "n_drop_requested": n_drop_sel,
                "cell_counts": (JL.counts if b.endswith("linkaware") else J.counts), "page_type": ptype, "n_dom_lines": len(dom_lines),
                "judge_ms": judge_ms, "reused_output_of": reused, "grid_hw": [gh, gw],
            }
            writers[(b, r)].write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

        def gen(key, enc_, **kw):
            if key not in cache:
                cache[key] = pr.generate(enc_, max_new_tokens=dec["max_new_tokens"], **kw)
            return cache[key]

        ref = gen("ref", enc)
        emit("generic_current", None, ref, 0, 0.0, None)
        if args.mode == "budget":
            sel = O.select_overlap(JL, 1.0)
            if len(sel):
                emit("dedup_overlap_linkaware", 1.0, gen(("ol", tuple(sel.tolist())), enc,
                     drop_vis=torch.as_tensor(sel), drop_layer=0), len(sel), judge_link_ms, 0)
            else:
                emit("dedup_overlap_linkaware", 1.0, ref, 0, judge_link_ms, 0, reused="generic_current")
            for r in ratios:
                c = int(round(r * Nv))
                seed = int.from_bytes(row["action_uid"].encode()[:8].ljust(8, b"0"), "little") ^ int(r * 1000)
                ts = time.perf_counter()
                s_ours = O.select_budget(J, c)
                ours_ms = judge_ms + (time.perf_counter() - ts) * 1000
                ts = time.perf_counter()
                s_link = O.select_budget(JL, c)
                link_ms = judge_link_ms + (time.perf_counter() - ts) * 1000
                plans = {"budget_ours": (s_ours, ours_ms), "budget_ours_linkaware": (s_link, link_ms),
                         "budget_random": (O.select_random(Nv, c, np.random.default_rng(seed)), 0.0),
                         "budget_ssp_like": (O.select_background_grid(J, c), judge_ms)}
                for b, (s_, cms) in plans.items():
                    assert len(s_) == c, (b, len(s_), c)
                    emit(b, r, gen((b, tuple(s_.tolist())), enc, drop_vis=torch.as_tensor(s_), drop_layer=0),
                         c, cms, 0)
                emit("budget_fastv", r, gen(("fastv", c), enc, fastv_count=c, fastv_layer=fastv_layer),
                     c, 0.0, fastv_layer)
        for r in (ratios if args.mode == "ratio" else []):
            ts = time.perf_counter()
            sel = O.select_overlap(J, r)
            sel_ms = (time.perf_counter() - ts) * 1000
            c = len(sel)
            seed = int.from_bytes(row["action_uid"].encode()[:8].ljust(8, b"0"), "little") ^ int(r * 1000)
            plans = {
                "dedup_overlap": (sel, 0, judge_ms + sel_ms),
                "dedup_random": (O.select_random(Nv, c, np.random.default_rng(seed)), 0, 0.0),
                "dedup_synergy_first": (O.select_synergy_first(J, c), 0, judge_ms),
                "drop_stage_layer2": (sel, L2, judge_ms + sel_ms),
                "drop_stage_layer4": (sel, L4, judge_ms + sel_ms),
                "guipruner_ssp_like": (O.select_background_grid(J, c), 0, judge_ms),
            }
            for b, (s, layer, cms) in plans.items():
                if c == 0:
                    emit(b, r, ref, 0, cms, layer, reused="generic_current")
                    continue
                res = gen((b, tuple(s.tolist()), layer), enc, drop_vis=torch.as_tensor(s), drop_layer=layer)
                emit(b, r, res, c, cms, layer)
            if c == 0:
                emit("fastv", r, ref, 0, 0.0, fastv_layer, reused="generic_current")
            else:
                res = gen(("fastv", c), enc, fastv_count=c, fastv_layer=fastv_layer)
                emit("fastv", r, res, c, 0.0, fastv_layer)
        for f in writers.values():
            f.flush()
        n += 1
        if n % 10 == 0:
            print(f"[{n}] Nv={Nv} overlap={J.counts['overlap']} type={ptype} ref_ok={P.parse(ref['text'])[0]}",
                  flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    for f in writers.values():
        f.close()
    print(f"done: {n} steps", flush=True)


if __name__ == "__main__":
    main()
