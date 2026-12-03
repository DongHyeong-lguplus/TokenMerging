"""Qwen3-VL (transformers 5.22) greedy generation with visual-token dropping.

The vision encoder runs once per observation (`encode`); `generate` can then be called many times
with different drop sets. Dropping happens either

* at the embedding stage (drop_layer=0): rows removed from inputs_embeds *and* from every DeepStack
  feature tensor (same visual indices), before any decoder layer;
* inside the LLM (drop_layer=L>0): layers 0..L-1 see the full sequence; hidden states, rotary
  cos/sin and the remaining DeepStack features are sliced before layer L (FastV-style).
  DeepStack adds features after decoder layers 0..len(deepstack)-1 (= 0,1,2 for Qwen3-VL-8B), so
  L=2 still injects deepstack[2] on the kept tokens; L>=3 is after all injections.

Kept tokens keep their original M-RoPE positions (protocol.positions.keep_original); decoded tokens
continue from max(original position)+1 as if nothing was dropped. Attention uses SDPA with
attention_mask=None (causal prefill, full attention for single-token decode), which is valid for a
single unpadded sequence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoProcessor, DynamicCache, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@dataclass
class Encoded:
    input_ids: torch.Tensor          # (1, S)
    inputs_embeds: torch.Tensor      # (1, S, D) with image features scattered in
    position_ids: torch.Tensor       # (3, 1, S) original M-RoPE positions
    visual_pos: torch.Tensor         # (Nv,) sequence indices of visual tokens, in feature order
    deepstack: list[torch.Tensor]    # each (Nv, D)
    grid_thw: torch.Tensor           # (1, 3) pre-merge patch grid
    grid_hw: tuple[int, int]         # merged grid = LLM visual token grid
    encoder_ms: float


class Qwen3VLPruner:
    def __init__(self, model_path: str, dtype=torch.bfloat16, device="cuda"):
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        self.device = device
        self.lm = self.model.model.language_model
        self.merge = self.model.model.visual.spatial_merge_size
        tok = self.processor.tokenizer
        self.eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}

    # ------------------------------------------------------------------ inputs
    def prepare(self, messages: list[dict]):
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.device)

    @torch.inference_mode()
    def encode(self, inputs) -> Encoded:
        m = self.model.model
        ids = inputs["input_ids"]
        embeds = m.get_input_embeddings()(ids)
        grid = inputs.get("image_grid_thw")
        visual_pos = torch.empty(0, dtype=torch.long, device=ids.device)
        deepstack, enc_ms, grid_hw = [], 0.0, (0, 0)
        if grid is not None:
            _sync(); t0 = time.perf_counter()
            out = m.get_image_features(inputs["pixel_values"], grid, return_dict=True)
            _sync(); enc_ms = (time.perf_counter() - t0) * 1000
            img = torch.cat(out.pooler_output, 0).to(embeds.dtype)
            deepstack = [torch.cat(f, 0).to(embeds.dtype) for f in out.deepstack_features]
            mask, _ = m.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=img)
            embeds = embeds.masked_scatter(mask, img)
            visual_pos = torch.nonzero(mask[0, :, 0]).squeeze(-1)
            grid_hw = (int(grid[0, 1]) // self.merge, int(grid[0, 2]) // self.merge)
            pos, _ = m.get_rope_index(ids, mm_token_type_ids=inputs["mm_token_type_ids"],
                                      image_grid_thw=grid, attention_mask=inputs["attention_mask"])
        else:
            S = ids.shape[1]
            pos = torch.arange(S, device=ids.device).view(1, 1, S).expand(3, 1, S)
        return Encoded(ids, embeds, pos, visual_pos, deepstack, grid, grid_hw, enc_ms)

    # ------------------------------------------------------------------ helpers
    def _layer_attn_scores_last(self, layer, h_in, cos, sin, cache, layer_idx, visual_pos):
        """Attention of the last query over visual keys at `layer` (mean over heads); FastV score."""
        attn = layer.self_attn
        x = layer.input_layernorm(h_in[:, -1:])
        q = attn.q_norm(attn.q_proj(x).view(1, 1, -1, attn.head_dim)).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, -1:], sin[:, -1:])
        k = cache.layers[layer_idx].keys                               # (1, kvH, S, hd)
        k = k.repeat_interleave(attn.num_key_value_groups, dim=1)
        w = torch.softmax((q @ k.transpose(-1, -2)).float() * attn.scaling, dim=-1)  # (1,H,1,S)
        return w.mean(1)[0, 0, visual_pos]

    # ------------------------------------------------------------------ main
    @torch.inference_mode()
    def generate(self, enc: Encoded, drop_vis: torch.Tensor | None = None, drop_layer: int = 0,
                 max_new_tokens: int = 1024, fastv_count: int | None = None, fastv_layer: int | None = None,
                 return_debug: bool = False):
        """drop_vis: indices into the visual-token list (0..Nv-1). fastv_count: drop that many visual
        tokens with the lowest last-token attention at layer fastv_layer-1, applied before fastv_layer."""
        S = enc.inputs_embeds.shape[1]
        dev = enc.inputs_embeds.device
        Nv = enc.visual_pos.numel()
        keep_vis = torch.ones(Nv, dtype=torch.bool, device=dev)
        if drop_vis is not None and len(drop_vis):
            keep_vis[torch.as_tensor(drop_vis, device=dev)] = False
        if fastv_count is not None:
            drop_layer = fastv_layer

        def seq_keep(kv):
            k = torch.ones(S, dtype=torch.bool, device=dev)
            k[enc.visual_pos[~kv]] = False
            return k

        h = enc.inputs_embeds
        pos = enc.position_ids
        cos, sin = self.lm.rotary_emb(h, pos)
        vis_mask = torch.zeros(S, dtype=torch.bool, device=dev)
        vis_mask[enc.visual_pos] = True
        ds = list(enc.deepstack)
        cache = DynamicCache(config=self.lm.config)

        _sync(); t0 = time.perf_counter()
        kept = None
        if drop_layer == 0 and fastv_count is None:
            kept = seq_keep(keep_vis)
            h, pos, cos, sin = h[:, kept], pos[:, :, kept], cos[:, kept], sin[:, kept]
            vis_mask = vis_mask[kept]
            ds = [d[keep_vis] for d in ds]
        for i, layer in enumerate(self.lm.layers):
            if i == drop_layer and drop_layer > 0:
                if fastv_count is not None:
                    keep_vis = torch.ones(Nv, dtype=torch.bool, device=dev)
                    if fastv_count > 0:
                        keep_vis[torch.topk(fastv_scores, fastv_count, largest=False).indices] = False
                kept = seq_keep(keep_vis)
                h, pos, cos, sin = h[:, kept], pos[:, :, kept], cos[:, kept], sin[:, kept]
                ds = [d[keep_vis] for d in ds]          # same visual indices as the hidden states
                vis_mask = vis_mask[kept]
            h_in = h
            h = layer(h, position_embeddings=(cos, sin), attention_mask=None, past_key_values=cache)
            if fastv_count is not None and i == drop_layer - 1:
                fastv_scores = self._layer_attn_scores_last(layer, h_in, cos, sin, cache, i, enc.visual_pos)
            if i < len(ds) and vis_mask.any():
                h = self.lm._deepstack_process(h, vis_mask[None], ds[i])
        logits = self.model.lm_head(self.lm.norm(h[:, -1:]))
        _sync(); prefill_ms = (time.perf_counter() - t0) * 1000

        next_pos = int(enc.position_ids.max()) + 1
        out_ids = []
        t1 = time.perf_counter()
        tok = int(logits[0, -1].argmax())
        for step in range(max_new_tokens):
            out_ids.append(tok)
            if tok in self.eos_ids:
                break
            x = self.lm.embed_tokens(torch.tensor([[tok]], device=dev))
            p = torch.full((3, 1, 1), next_pos + step, device=dev, dtype=torch.long)
            c, s = self.lm.rotary_emb(x, p)
            for layer in self.lm.layers:
                x = layer(x, position_embeddings=(c, s), attention_mask=None, past_key_values=cache)
            tok = int(self.model.lm_head(self.lm.norm(x))[0, -1].argmax())
        _sync(); decode_ms = (time.perf_counter() - t1) * 1000

        text = self.processor.tokenizer.decode(out_ids, skip_special_tokens=True)
        res = {"text": text, "n_generated": len(out_ids), "prefill_ms": prefill_ms, "decode_ms": decode_ms,
               "n_prompt_full": S, "n_prompt_kept": int(kept.sum()) if kept is not None else S,
               "n_visual_dropped": int((~keep_vis).sum()),
               "first_logits": logits[0, -1].float()}
        if return_debug:
            res["kept_seq"] = kept
            res["kept_positions"] = pos
            res["keep_vis"] = keep_vis
        return res

    # ------------------------------------------------------------------ progressive (multi-stage)
    def _layer_attn_scores_rows(self, layer, h_in, cos, sin, cache, layer_idx, rows):
        """Attention of query rows `rows` (indices into the current sequence) over all current keys at
        `layer`, mean over heads and rows -> (S_cur,). Rows must lie after every scored key (causal)."""
        attn = layer.self_attn
        x = layer.input_layernorm(h_in[:, rows])
        q = attn.q_norm(attn.q_proj(x).view(1, len(rows), -1, attn.head_dim)).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, rows], sin[:, rows])
        k = cache.layers[layer_idx].keys.repeat_interleave(attn.num_key_value_groups, dim=1)
        w = torch.softmax((q @ k.transpose(-1, -2)).float() * attn.scaling, dim=-1)   # (1,H,R,S)
        return w.mean((1, 2))[0]

    @torch.inference_mode()
    def generate_progressive(self, enc: Encoded, prunable: torch.Tensor, group: torch.Tensor,
                             stages: list[tuple[int, float]], score: str = "last", pool: str = "joint",
                             tail_rows: int = 1, seed: int = 0, max_new_tokens: int = 1024):
        """Multi-stage token dropping inside the LLM (FastV/PyramidDrop-style) over a prunable set.

        prunable: (P,) sequence indices that may be dropped (here: visual + viewport-DOM tokens), sorted.
        group:    (P,) int group id per prunable token (0 = image, 1 = DOM).
        stages:   [(layer L, keep_frac)] ascending L; before layer L only round(keep_frac * P0) prunable
                  tokens stay (cumulative, P0 = initial count; per group when pool="per_group").
        score:    "last"  = attention of the last prompt token at layer L-1 (FastV),
                  "tail"  = mean attention of the last `tail_rows` prompt tokens at layer L-1,
                  "random"= uniform random among alive tokens (control).
        Every non-prunable token (query side) is always kept. Kept tokens keep original M-RoPE positions;
        DeepStack features are sliced with the same visual indices.
        Returns the usual result dict plus "alive": list of (P,) bool arrays, one per stage."""
        S = enc.inputs_embeds.shape[1]
        dev = enc.inputs_embeds.device
        prunable = prunable.to(dev)
        group = group.to(dev)
        P = prunable.numel()
        alive_p = torch.ones(P, dtype=torch.bool, device=dev)
        cur = torch.arange(S, device=dev)                       # original index of each current token
        is_vis = torch.zeros(S, dtype=torch.bool, device=dev)
        is_vis[enc.visual_pos] = True
        vis_rank = torch.full((S,), -1, dtype=torch.long, device=dev)
        vis_rank[enc.visual_pos] = torch.arange(enc.visual_pos.numel(), device=dev)
        p_rank = torch.full((S,), -1, dtype=torch.long, device=dev)
        p_rank[prunable] = torch.arange(P, device=dev)
        n0 = {int(g): int((group == g).sum()) for g in group.unique()} if P else {}
        gen = torch.Generator(device="cpu").manual_seed(seed)
        stage_at = dict(stages)
        assert all(L > 0 for L in stage_at), "use generate(drop_vis=...) for embedding-stage drops"

        h, pos = enc.inputs_embeds, enc.position_ids
        cos, sin = self.lm.rotary_emb(h, pos)
        ds = list(enc.deepstack)
        cache = DynamicCache(config=self.lm.config)
        alive_log, scores = [], None
        _sync(); t0 = time.perf_counter()
        for i, layer in enumerate(self.lm.layers):
            if i in stage_at and P:
                frac = stage_at[i]
                # score of each prunable token still in the sequence
                in_cur = p_rank[cur] >= 0
                pidx = p_rank[cur[in_cur]]                       # prunable ids currently alive
                if score == "random":
                    sc = torch.rand(len(pidx), generator=gen).to(dev)
                else:
                    sc = scores[in_cur]
                keep_new = torch.zeros(P, dtype=torch.bool, device=dev)
                groups = [None] if pool == "joint" else sorted(n0)
                for g in groups:
                    m = torch.ones(len(pidx), dtype=torch.bool, device=dev) if g is None else group[pidx] == g
                    k = round(frac * (P if g is None else n0[g]))
                    cand = pidx[m]
                    if k >= len(cand):
                        keep_new[cand] = True
                    elif k > 0:
                        keep_new[cand[torch.topk(sc[m], k).indices]] = True
                alive_p = alive_p & keep_new
                keep_cur = (p_rank[cur] < 0) | alive_p[p_rank[cur].clamp(min=0)]
                h, pos, cos, sin = h[:, keep_cur], pos[:, :, keep_cur], cos[:, keep_cur], sin[:, keep_cur]
                cur = cur[keep_cur]
                if i < len(ds):
                    vis_alive = vis_rank[cur[is_vis[cur]]]
                    ds = [d[vis_alive] for d in enc.deepstack]
                alive_log.append(alive_p.clone().cpu().numpy())
            h_in = h
            h = layer(h, position_embeddings=(cos, sin), attention_mask=None, past_key_values=cache)
            if (i + 1) in stage_at and score != "random":
                rows = list(range(h_in.shape[1] - (1 if score == "last" else tail_rows), h_in.shape[1]))
                scores = self._layer_attn_scores_rows(layer, h_in, cos, sin, cache, i, rows)
            vm = is_vis[cur]
            if i < len(ds) and vm.any():
                h = self.lm._deepstack_process(h, vm[None], ds[i])
        logits = self.model.lm_head(self.lm.norm(h[:, -1:]))
        _sync(); prefill_ms = (time.perf_counter() - t0) * 1000

        next_pos = int(enc.position_ids.max()) + 1
        out_ids = []
        t1 = time.perf_counter()
        tok = int(logits[0, -1].argmax())
        for step in range(max_new_tokens):
            out_ids.append(tok)
            if tok in self.eos_ids:
                break
            x = self.lm.embed_tokens(torch.tensor([[tok]], device=dev))
            p_ = torch.full((3, 1, 1), next_pos + step, device=dev, dtype=torch.long)
            c, s_ = self.lm.rotary_emb(x, p_)
            for layer in self.lm.layers:
                x = layer(x, position_embeddings=(c, s_), attention_mask=None, past_key_values=cache)
            tok = int(self.model.lm_head(self.lm.norm(x))[0, -1].argmax())
        _sync(); decode_ms = (time.perf_counter() - t1) * 1000
        n_vis_drop = int((~alive_p & (group == 0)).sum()) if P else 0
        return {"text": self.processor.tokenizer.decode(out_ids, skip_special_tokens=True),
                "n_generated": len(out_ids), "prefill_ms": prefill_ms, "decode_ms": decode_ms,
                "n_prompt_full": S, "n_prompt_kept": int(cur.numel()), "n_visual_dropped": n_vis_drop,
                "first_logits": logits[0, -1].float(), "alive": alive_log}

    # ------------------------------------------------------------------ generic token ops
    @torch.inference_mode()
    def vit_last_attention(self, inputs) -> torch.Tensor:
        """FlashVID '[CLS] attention' for one image: softmax attention of the last ViT block, mean over heads
        and queries, averaged over each 2x2 merge window -> (Nv,) in LLM visual-token order."""
        vis = self.model.model.visual
        attn = vis.blocks[-1].attn
        cap = {}

        def hook(mod, args, kwargs):
            cap["h"] = args[0] if args else kwargs["hidden_states"]
            cap["pe"] = kwargs.get("position_embeddings")
        hd = attn.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            self.model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"], return_dict=True)
        finally:
            hd.remove()
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
        h = cap["h"]
        L = h.shape[0]
        q, k, _ = attn.qkv(h).reshape(L, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = cap["pe"]
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k = q.transpose(0, 1), k.transpose(0, 1)                    # (H, L, d)
        acc = torch.zeros(L, dtype=torch.float32, device=h.device)
        for hh in range(q.shape[0]):                                    # per head to bound memory
            w = torch.softmax((q[hh] @ k[hh].T).float() * attn.scaling, dim=-1)
            acc += w.mean(0)
        acc /= q.shape[0]
        m = self.merge ** 2
        return acc.view(-1, m).mean(-1)

    @torch.inference_mode()
    def generate_ops(self, enc: Encoded, keep_seq: torch.Tensor | None = None,
                     embed_override: tuple[torch.Tensor, torch.Tensor] | None = None,
                     ops: dict | None = None, max_new_tokens: int = 1024):
        """General prefill with token ops; kept tokens keep original M-RoPE positions.

        keep_seq:       (S,) bool, embedding-stage keep mask over the whole sequence (any token type)
        embed_override: (seq indices, rows) written into inputs_embeds before dropping (e.g. merged features)
        ops:            {L: fn(ctx) -> (keep_cur (S_cur,) bool, h_new or None)} applied before layer L>0;
                        ctx = dict(h, cur (original indices), scores (last-token attention at layer L-1 over
                        the current sequence)). h_new may replace hidden states of the current sequence
                        (e.g. cluster means written into centre tokens) before the keep mask is applied.
        """
        ops = ops or {}
        S = enc.inputs_embeds.shape[1]
        dev = enc.inputs_embeds.device
        is_vis = torch.zeros(S, dtype=torch.bool, device=dev)
        is_vis[enc.visual_pos] = True
        vis_rank = torch.full((S,), -1, dtype=torch.long, device=dev)
        vis_rank[enc.visual_pos] = torch.arange(enc.visual_pos.numel(), device=dev)
        h, pos = enc.inputs_embeds, enc.position_ids
        if embed_override is not None:
            h = h.clone()
            h[0, embed_override[0].to(dev)] = embed_override[1].to(h.dtype)
        cos, sin = self.lm.rotary_emb(h, pos)
        cur = torch.arange(S, device=dev)
        ds = list(enc.deepstack)
        if keep_seq is not None:
            keep_seq = keep_seq.to(dev)
            h, pos, cos, sin, cur = h[:, keep_seq], pos[:, :, keep_seq], cos[:, keep_seq], sin[:, keep_seq], cur[keep_seq]
            ds = [d[vis_rank[cur[is_vis[cur]]]] for d in enc.deepstack]
        cache = DynamicCache(config=self.lm.config)
        scores = None
        _sync(); t0 = time.perf_counter()
        for i, layer in enumerate(self.lm.layers):
            if i in ops and i > 0:
                keep_cur, h_new = ops[i]({"h": h, "cur": cur, "scores": scores})
                if h_new is not None:
                    h = h_new
                keep_cur = keep_cur.to(dev)
                h, pos, cos, sin, cur = h[:, keep_cur], pos[:, :, keep_cur], cos[:, keep_cur], sin[:, keep_cur], cur[keep_cur]
                if i < len(ds):
                    ds = [d[vis_rank[cur[is_vis[cur]]]] for d in enc.deepstack]
            h_in = h
            h = layer(h, position_embeddings=(cos, sin), attention_mask=None, past_key_values=cache)
            if (i + 1) in ops:
                scores = self._layer_attn_scores_rows(layer, h_in, cos, sin, cache, i, [h_in.shape[1] - 1])
            vm = is_vis[cur]
            if i < len(ds) and vm.any():
                h = self.lm._deepstack_process(h, vm[None], ds[i])
        logits = self.model.lm_head(self.lm.norm(h[:, -1:]))
        _sync(); prefill_ms = (time.perf_counter() - t0) * 1000
        next_pos = int(enc.position_ids.max()) + 1
        out_ids = []
        t1 = time.perf_counter()
        tok = int(logits[0, -1].argmax())
        for step in range(max_new_tokens):
            out_ids.append(tok)
            if tok in self.eos_ids:
                break
            x = self.lm.embed_tokens(torch.tensor([[tok]], device=dev))
            p_ = torch.full((3, 1, 1), next_pos + step, device=dev, dtype=torch.long)
            c, s_ = self.lm.rotary_emb(x, p_)
            for layer in self.lm.layers:
                x = layer(x, position_embeddings=(c, s_), attention_mask=None, past_key_values=cache)
            tok = int(self.model.lm_head(self.lm.norm(x))[0, -1].argmax())
        _sync(); decode_ms = (time.perf_counter() - t1) * 1000
        return {"text": self.processor.tokenizer.decode(out_ids, skip_special_tokens=True),
                "n_generated": len(out_ids), "prefill_ms": prefill_ms, "decode_ms": decode_ms,
                "n_prompt_full": S, "n_prompt_kept": int(cur.numel()),
                "n_prompt_embed": int(keep_seq.sum()) if keep_seq is not None else S,
                "n_visual_dropped": int(enc.visual_pos.numel() - is_vis[cur].sum()),
                "first_logits": logits[0, -1].float()}

    @torch.inference_mode()
    def reference_generate(self, inputs, max_new_tokens: int):
        """HF generate() path, used only by tests for equivalence."""
        out = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        return self.processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
