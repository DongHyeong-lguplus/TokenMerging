"""Multimodal-Mind2Web dev_subset pilot (offline, teacher forcing, multiple-choice grounding).

Pilot-only runner until T1 (src/wac) exists. Numbers that the repo configs define
(dev_subset split / n_tasks / sample_seed, viewport, decoding) are read from configs/.
Protocol choices that the configs do not define yet are CLI args and are saved to
<run_dir>/run_config.json:

  --n-candidates   total candidates per step (all positives + sampled negatives)
  --crop           'target' = viewport-sized crop that contains the gold element
                   (SeeAct MM-Mind2Web convention), 'top' = top of page
  --channels       'text+screenshot' or 'text'

Metrics follow Mind2Web: element accuracy, operation F1 (token F1 of "OP VALUE"),
step success (element correct and operation string exact match). Reported both
step-micro and task-macro.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from lxml import html as lxml_html
from openai import OpenAI
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
HF_DS = (Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
         / "hub/datasets--osunlp--Multimodal-Mind2Web/snapshots")
META_COLS = ["action_uid", "annotation_id", "confirmed_task", "operation", "pos_candidates",
             "neg_candidates", "action_reprs", "target_action_index", "website", "domain"]
KEEP_ATTRS = ["role", "type", "name", "id", "aria-label", "placeholder", "title", "alt", "value",
              "input_value", "href"]
LETTERS = [f"{a}{b}" for a in ["", "A", "B", "C"] for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"][:104]


def load_yaml(name: str) -> dict:
    return yaml.safe_load((REPO / "configs" / name).read_text())


def split_files(split: str) -> list[Path]:
    snaps = sorted(HF_DS.iterdir())
    files = sorted((snaps[-1] / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet for split {split} under {snaps[-1]}")
    return files


def sample_tasks(files: list[Path], n_tasks: int, seed: int) -> list[str]:
    ids = set()
    for f in files:
        ids.update(pq.read_table(f, columns=["annotation_id"]).column(0).to_pylist())
    ids = sorted(ids)
    return sorted(random.Random(seed).sample(ids, min(n_tasks, len(ids))))


def iter_steps(files: list[Path], keep: set[str]):
    """Yield rows (dicts) for selected tasks, reading row groups lazily."""
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            meta = pf.read_row_group(rg, columns=["annotation_id"]).column(0).to_pylist()
            idx = [i for i, a in enumerate(meta) if a in keep]
            if not idx:
                continue
            tbl = pf.read_row_group(rg, columns=META_COLS + ["cleaned_html", "screenshot"])
            for i in idx:
                yield tbl.slice(i, 1).to_pylist()[0]


def describe(cand: dict, tree) -> str:
    attrs = json.loads(cand["attributes"])
    node = tree.xpath(f'//*[@backend_node_id="{cand["backend_node_id"]}"]') if tree is not None else []
    text = ""
    if node:
        text = " ".join(" ".join(node[0].itertext()).split())[:120]
    kv = [f'{k}="{str(attrs[k])[:60]}"' for k in KEEP_ATTRS if attrs.get(k)]
    return f"<{cand['tag']} {' '.join(kv)}> {text}".strip()


def crop_image(png: bytes, bbox: str | None, vw: int, vh: int, mode: str) -> Image.Image:
    im = Image.open(io.BytesIO(png)).convert("RGB")
    W, H = im.size
    top = 0
    if mode == "target" and bbox:
        x, y, w, h = (float(v) for v in bbox.split(","))
        top = int(min(max(y + h / 2 - vh / 2, 0), max(H - vh, 0)))
    return im.crop((0, top, min(W, vw), min(H, top + vh)))


def to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


SYSTEM = (
    "You are a web agent. Given a task, the previous actions, the current web page and a list of "
    "candidate elements, choose the single element to act on next and the operation.\n"
    "Answer in exactly this format and nothing else:\n"
    "ELEMENT: <letter of the candidate>\nACTION: <CLICK|TYPE|SELECT>\nVALUE: <text to type or option to "
    "select; empty for CLICK>"
)


def build_messages(row, cands_desc, image, channels):
    prev = row["action_reprs"][: int(row["target_action_index"])]
    prev_txt = "\n".join(prev) if prev else "None"
    opts = "\n".join(f"{LETTERS[i]}. {d}" for i, d in enumerate(cands_desc))
    text = (f"Task: {row['confirmed_task']}\n\nPrevious actions:\n{prev_txt}\n\n"
            f"Candidate elements:\n{opts}\n\nWhat is the next action?")
    content = [{"type": "text", "text": text}]
    if "screenshot" in channels:
        content = [{"type": "image_url", "image_url": {"url": to_data_url(image)}}] + content
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def parse(out: str):
    el = re.search(r"ELEMENT:\s*([A-Z]{1,2})\b", out)
    op = re.search(r"ACTION:\s*(CLICK|TYPE|SELECT)", out, re.I)
    val = re.search(r"VALUE:\s*(.*)", out)
    return (el.group(1) if el else None, op.group(1).upper() if op else None,
            val.group(1).strip() if val else "")


def op_string(op: str | None, value: str) -> str:
    if op is None:
        return ""
    return op if op == "CLICK" else f"{op} {value}".strip()


def norm(s: str) -> str:
    """Lowercase and turn punctuation into spaces (gold values are stored as e.g. '02 30 PM')."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s.lower()).split())


def token_f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = defaultdict(int)
    for t in g:
        common[t] += 1
    hit = 0
    for t in p:
        if common[t] > 0:
            hit += 1
            common[t] -= 1
    if hit == 0:
        return 0.0
    prec, rec = hit / len(p), hit / len(g)
    return 2 * prec * rec / (prec + rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--model", default=None, help="models.yaml id (default: baselines.defaults.model)")
    ap.add_argument("--channels", choices=["text+screenshot", "text"], required=True)
    ap.add_argument("--n-candidates", type=int, required=True)
    ap.add_argument("--crop", choices=["target", "top"], required=True)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--limit-steps", type=int, default=None, help="debug only")
    args = ap.parse_args()

    bench = load_yaml("benchmarks.yaml")
    baselines = load_yaml("baselines.yaml")
    models = load_yaml("models.yaml")["models"]
    proto = load_yaml("protocol.yaml")
    if args.baseline not in baselines["baselines"]:
        raise SystemExit(f"unknown baseline {args.baseline}")
    model_id = args.model or baselines["defaults"]["model"]
    hf_id = models[model_id]["hf_id"]
    m2w = bench["benchmarks"]["mm_mind2web"]
    dev = m2w["dev_subset"]
    vp = bench["common"]["viewport"]
    dec = proto["decoding"]

    run_dir = REPO / proto["logging"]["dir"].format(
        benchmark="mm_mind2web_dev", baseline=args.baseline, model=model_id, run_idx=args.run)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} exists; refusing to overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)

    files = split_files(dev["split"])
    tasks = sample_tasks(files, dev["n_tasks"], dev["sample_seed"])
    cfg = {"args": vars(args), "hf_id": hf_id, "dev_subset": dev, "viewport": vp, "decoding": dec,
           "tasks": tasks, "files": [str(f) for f in files]}
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    served = client.models.list().data[0].id
    assert served == hf_id, f"server serves {served}, expected {hf_id}"

    steps_f = (run_dir / "steps.jsonl").open("w")
    n = 0
    for row in iter_steps(files, set(tasks)):
        t0 = time.perf_counter()
        pos = [json.loads(c) for c in row["pos_candidates"]]
        neg = [json.loads(c) for c in row["neg_candidates"]]
        rng = random.Random(f"{dev['sample_seed']}:{row['action_uid']}")
        k_neg = max(args.n_candidates - len(pos), 0)
        cands = pos + rng.sample(neg, min(k_neg, len(neg)))
        rng.shuffle(cands)
        pos_ids = {c["backend_node_id"] for c in pos}
        try:
            tree = lxml_html.fromstring(row["cleaned_html"])
        except Exception:
            tree = None
        descs = [describe(c, tree) for c in cands]
        bbox = json.loads(pos[0]["attributes"]).get("bounding_box_rect") if pos else None
        image = crop_image(row["screenshot"]["bytes"], bbox, vp["width"], vp["height"], args.crop)
        msgs = build_messages(row, descs, image, args.channels)
        t_prep = time.perf_counter()

        out, usage, ttft, err = "", None, None, None
        try:
            stream = client.chat.completions.create(
                model=hf_id, messages=msgs, temperature=dec["temperature"],
                max_tokens=dec["max_new_tokens"], seed=dev["sample_seed"], stream=True,
                stream_options={"include_usage": True})
            for ch in stream:
                if ch.choices and ch.choices[0].delta.content:
                    if ttft is None:
                        ttft = (time.perf_counter() - t_prep) * 1000
                    out += ch.choices[0].delta.content
                if ch.usage:
                    usage = ch.usage
        except Exception as e:  # keep going; recorded as error
            err = repr(e)
        t_end = time.perf_counter()

        letter, op, val = parse(out)
        chosen = cands[LETTERS.index(letter)] if letter in LETTERS[: len(cands)] else None
        gold = json.loads(row["operation"])
        gold_str = op_string(gold["op"], gold["value"])
        pred_str = op_string(op, val)
        ele_ok = bool(chosen and chosen["backend_node_id"] in pos_ids)
        f1 = token_f1(pred_str, gold_str)
        rec = {
            # ids
            "episode_id": row["annotation_id"], "benchmark": "mm_mind2web_dev", "task_id": row["annotation_id"],
            "seed": dev["sample_seed"], "baseline": args.baseline, "model": model_id, "run_idx": args.run,
            "step": int(row["target_action_index"]), "action_uid": row["action_uid"],
            "mode": "na",
            # tokens
            "tok_protected": None, "tok_memory": None, "tok_current_text": None, "tok_current_visual": None,
            "tok_generated": usage.completion_tokens if usage else None,
            "tok_prompt_total": usage.prompt_tokens if usage else None,
            # cache
            "cache_len_before": None, "cache_len_after": None, "evicted_tokens": None, "dropped_observations": None,
            # time
            "ttft_ms": ttft, "prefill_ms": None, "decode_ms": None, "encoder_ms": None,
            "compression_ms": None, "env_ms": (t_prep - t0) * 1000, "step_total_ms": (t_end - t0) * 1000,
            # compute
            "prefill_flops_est": None, "decode_flops_est": None, "peak_gpu_mem_mb": None,
            # action
            "action": out, "action_valid": chosen is not None and op is not None, "error": err,
            "obs_snapshot_path": None,
            # mind2web metrics
            "n_candidates": len(cands), "gold_op": gold_str, "pred_op": pred_str,
            "element_correct": ele_ok, "op_f1": f1, "step_success": ele_ok and norm(pred_str) == norm(gold_str),
            "website": row["website"], "domain": row["domain"],
        }
        steps_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        steps_f.flush()
        n += 1
        if n % 25 == 0:
            print(f"[{n}] last ele_ok={ele_ok} f1={f1:.2f} prompt_tok={rec['tok_prompt_total']}", flush=True)
        if args.limit_steps and n >= args.limit_steps:
            break
    steps_f.close()
    print(f"done: {n} steps -> {run_dir}")


if __name__ == "__main__":
    main()
