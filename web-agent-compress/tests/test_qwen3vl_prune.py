"""GPU tests for wac.backends.qwen3vl_prune (needs Qwen3-VL-8B and MM-Mind2Web in the HF cache).

1. no-drop custom loop == HF generate() (greedy text), with and without screenshot
2. embedding-stage drop == HF language_model.forward on the subset with explicit position_ids,
   visual_pos_masks and DeepStack features sliced at the same visual indices (first-token logits)
3. kept tokens keep their original M-RoPE position ids
4. drop_layer>0 with an empty drop set == no drop
"""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")

N_STEPS = int(os.environ.get("WAC_TEST_STEPS", "3"))


@pytest.fixture(scope="module")
def setup():
    import m2w_patchdrop as R
    import m2w_pilot as P
    from lxml import html as lxml_html
    from wac.backends.qwen3vl_prune import Qwen3VLPruner

    bench = P.load_yaml("benchmarks.yaml")
    dev = bench["benchmarks"]["mm_mind2web"]["dev_subset"]
    vp = bench["common"]["viewport"]
    hf_id = P.load_yaml("models.yaml")["models"]["qwen3vl_8b"]["hf_id"]
    files = P.split_files(dev["split"])
    tasks = P.sample_tasks(files, dev["n_tasks"], dev["sample_seed"])
    pr = Qwen3VLPruner(hf_id)
    msgs = []
    for row in P.iter_steps(files, set(tasks)):
        cands = [json.loads(c) for c in row["pos_candidates"]][:1] + [json.loads(c) for c in row["neg_candidates"]][:9]
        tree = lxml_html.fromstring(row["cleaned_html"])
        descs = [P.describe(c, tree) for c in cands]
        bbox = json.loads(cands[0]["attributes"]).get("bounding_box_rect")
        img = P.crop_image(row["screenshot"]["bytes"], bbox, vp["width"], vp["height"], "top")
        _, lines = R.viewport_elements(row, tree, 0, img.size[0], img.size[1], 150)
        msgs.append((R.build_messages(row, descs, lines[:40], img), R.build_messages(row, descs, lines[:40], None)))
        if len(msgs) >= N_STEPS:
            break
    return pr, msgs


def test_no_drop_matches_hf_generate(setup):
    pr, msgs = setup
    for with_img, txt in msgs:
        for m in (with_img, txt):
            inputs = pr.prepare(m)
            ours = pr.generate(pr.encode(inputs), max_new_tokens=48)["text"]
            ref = pr.reference_generate(inputs, max_new_tokens=48)
            assert ours.strip() == ref.strip(), (ours, ref)


@torch.inference_mode()
def test_embedding_drop_matches_hf_forward_on_subset(setup):
    pr, msgs = setup
    lm = pr.lm
    for with_img, _ in msgs:
        enc = pr.encode(pr.prepare(with_img))
        Nv = enc.visual_pos.numel()
        drop = torch.arange(0, Nv, 3, device=enc.visual_pos.device)        # every 3rd visual token
        res = pr.generate(enc, drop_vis=drop, drop_layer=0, max_new_tokens=1, return_debug=True)
        keep_vis = torch.ones(Nv, dtype=torch.bool, device=drop.device)
        keep_vis[drop] = False
        kept = res["kept_seq"]
        vis_mask = torch.zeros(enc.inputs_embeds.shape[1], dtype=torch.bool, device=drop.device)
        vis_mask[enc.visual_pos] = True
        out = lm(inputs_embeds=enc.inputs_embeds[:, kept], position_ids=enc.position_ids[:, :, kept],
                 visual_pos_masks=vis_mask[kept][None], deepstack_visual_embeds=[d[keep_vis] for d in enc.deepstack],
                 use_cache=False)
        ref_logits = pr.model.lm_head(out.last_hidden_state[:, -1])[0].float()
        assert torch.allclose(res["first_logits"], ref_logits, atol=0.5, rtol=0.02)
        assert int(res["first_logits"].argmax()) == int(ref_logits.argmax())
        # 3. original positions kept
        assert torch.equal(res["kept_positions"], enc.position_ids[:, :, kept])
        assert res["n_visual_dropped"] == len(drop)


def test_layer_drop_empty_equals_ref(setup):
    pr, msgs = setup
    enc = pr.encode(pr.prepare(msgs[0][0]))
    a = pr.generate(enc, max_new_tokens=32)["text"]
    for L in (2, 4):
        b = pr.generate(enc, drop_vis=torch.tensor([], dtype=torch.long), drop_layer=L, max_new_tokens=32)["text"]
        assert a == b


@torch.inference_mode()
def test_progressive_keep_all_equals_ref_and_single_stage_equals_fastv(setup):
    """5. multi-stage dropper: keep_frac=1 at every stage == no drop; one stage over the visual tokens
    with the last-token score == the existing FastV path (same layer, same count)."""
    pr, msgs = setup
    for with_img, _ in msgs:
        enc = pr.encode(pr.prepare(with_img))
        Nv = enc.visual_pos.numel()
        ref = pr.generate(enc, max_new_tokens=24)
        grp = torch.zeros(Nv, dtype=torch.long)
        a = pr.generate_progressive(enc, enc.visual_pos.cpu(), grp, [(2, 1.0), (9, 1.0)], score="last",
                                    max_new_tokens=24)
        assert a["text"] == ref["text"]
        assert torch.allclose(a["first_logits"], ref["first_logits"], atol=1e-3)
        k = round(0.5 * Nv)
        b = pr.generate_progressive(enc, enc.visual_pos.cpu(), grp, [(2, 0.5)], score="last", max_new_tokens=24)
        f = pr.generate(enc, fastv_count=Nv - k, fastv_layer=2, max_new_tokens=24)
        assert b["n_visual_dropped"] == f["n_visual_dropped"] == Nv - k
        assert torch.allclose(b["first_logits"], f["first_logits"], atol=1e-3) and b["text"] == f["text"]
        # stages are cumulative and monotone
        c = pr.generate_progressive(enc, enc.visual_pos.cpu(), grp, [(2, 0.5), (9, 0.25), (18, 0.1)],
                                    score="tail", tail_rows=8, max_new_tokens=4)
        al = c["alive"]
        assert [int(x.sum()) for x in al] == [round(0.5 * Nv), round(0.25 * Nv), round(0.1 * Nv)]
        assert all((al[i + 1] <= al[i]).all() for i in range(len(al) - 1))


@torch.inference_mode()
def test_generate_ops_matches_existing_paths(setup):
    """6. generate_ops: no op == generate; embedding keep mask over visual tokens == generate(drop_vis);
    an op at layer 2 keeping top last-token-attention visual tokens == the FastV path."""
    pr, msgs = setup
    for with_img, _ in msgs:
        enc = pr.encode(pr.prepare(with_img))
        S, Nv = enc.inputs_embeds.shape[1], enc.visual_pos.numel()
        ref = pr.generate(enc, max_new_tokens=16)
        a = pr.generate_ops(enc, max_new_tokens=16)
        assert a["text"] == ref["text"] and torch.allclose(a["first_logits"], ref["first_logits"], atol=1e-3)
        drop = torch.arange(0, Nv, 3, device=enc.visual_pos.device)
        keep = torch.ones(S, dtype=torch.bool, device=drop.device)
        keep[enc.visual_pos[drop]] = False
        b = pr.generate_ops(enc, keep_seq=keep, max_new_tokens=16)
        e = pr.generate(enc, drop_vis=drop, drop_layer=0, max_new_tokens=16)
        assert torch.allclose(b["first_logits"], e["first_logits"], atol=1e-3) and b["text"] == e["text"]
        k = Nv // 2

        def op(ctx):
            isv = torch.zeros(S, dtype=torch.bool, device=drop.device)
            isv[enc.visual_pos] = True
            vp = torch.nonzero(isv[ctx["cur"]]).squeeze(-1)
            kc = torch.ones(len(ctx["cur"]), dtype=torch.bool, device=drop.device)
            kc[vp] = False
            kc[vp[torch.topk(ctx["scores"][vp], k).indices]] = True
            return kc, None
        c = pr.generate_ops(enc, ops={2: op}, max_new_tokens=16)
        f = pr.generate(enc, fastv_count=Nv - k, fastv_layer=2, max_new_tokens=16)
        assert torch.allclose(c["first_logits"], f["first_logits"], atol=1e-3) and c["text"] == f["text"]
        att = pr.vit_last_attention(pr.prepare(with_img))
        assert att.shape == (Nv,) and torch.isfinite(att).all()
