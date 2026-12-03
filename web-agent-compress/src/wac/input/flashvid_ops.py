"""FlashVID building blocks for a single screenshot / a DOM token span.

Ported from the reference implementation (github.com/Fanziyang-v/FlashVID @ 983cce6, MIT license,
flashvid/token_selection.py::attn_div_based_token_selection and flashvid/utils.py::dpc_knn,
segment_compression). The reference targets transformers 4.57 video inputs only; the temporal tree
merging (TSTM across frames) has no counterpart for one image, so for a single frame FlashVID reduces to
  ADTS (attention-calibrated max-min diversity selection, alpha of the budget)
  + spatial DPC-kNN clustering of the remaining tokens, each cluster averaged into its centre token
  (+ optionally a FastV step inside the LLM).
"""

from __future__ import annotations

import math

import torch


def adts_select(features: torch.Tensor, attn: torch.Tensor, k: int) -> torch.Tensor:
    """features (N, D), attn (N,) -> sorted indices of k tokens (reference: attn_div_based_token_selection)."""
    N = features.shape[0]
    if k <= 0:
        return torch.zeros(0, dtype=torch.long, device=features.device)
    if k >= N:
        return torch.arange(N, device=features.device)
    f = features.float()
    f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dist = (1.0 - f @ f.T) * (attn.float() * 1e6)[None, :]
    keep = torch.zeros(k, dtype=torch.long, device=features.device)
    min_d = torch.topk(dist, k=2, dim=0, largest=False).values[1]
    keep[0] = torch.argmax(min_d)
    for i in range(1, k):
        md = dist[keep[:i]].min(dim=0).values
        md[keep[:i]] = -1
        keep[i] = torch.argmax(md)
    return keep.sort().values


def dpc_knn(features: torch.Tensor, num_clusters: int, k: int = 7):
    """features (N, D) -> (cluster id per token (N,), centre indices (C,)). Reference: utils.dpc_knn."""
    N, D = features.shape
    num_clusters = min(num_clusters, N)
    if num_clusters <= 0:
        return torch.zeros(N, dtype=torch.long, device=features.device), torch.zeros(0, dtype=torch.long,
                                                                                      device=features.device)
    d = torch.cdist(features.float()[None], features.float()[None])[0] / math.sqrt(D)
    kk = min(k, N)
    nearest = torch.topk(d, k=kk, dim=-1, largest=False).values
    density = torch.mean(-(nearest ** 2), dim=-1).exp()
    higher = density[None, :] > density[:, None]
    dist_hi = torch.where(higher, d, d.max()).min(dim=-1).values
    score = dist_hi * density
    centres = torch.topk(score, k=num_clusters).indices
    cid = torch.argmin(d[:, centres], dim=-1)
    cid[centres] = torch.arange(num_clusters, device=features.device)
    return cid, centres


def merge_clusters(features: torch.Tensor, cid: torch.Tensor, n: int) -> torch.Tensor:
    """Mean feature per cluster (n, D)."""
    out = torch.zeros(n, features.shape[1], dtype=torch.float32, device=features.device)
    out.index_add_(0, cid, features.float())
    cnt = torch.bincount(cid, minlength=n).clamp_min(1).unsqueeze(-1)
    return (out / cnt).to(features.dtype)


def flashvid_single(features: torch.Tensor, attn: torch.Tensor, budget: int, alpha: float = 0.7,
                    knn_k: int = 7):
    """One frame / one span: keep `budget` tokens = ADTS(ceil(alpha*budget)) + DPC-kNN centres of the rest
    (merged). Returns (kept indices sorted, kept features aligned with them)."""
    N = features.shape[0]
    if budget >= N:
        return torch.arange(N, device=features.device), features
    n_sel = math.ceil(budget * alpha)
    sel = adts_select(features, attn, n_sel)
    rest_mask = torch.ones(N, dtype=torch.bool, device=features.device)
    rest_mask[sel] = False
    rest = torch.nonzero(rest_mask).squeeze(-1)
    n_merge = budget - len(sel)
    keep_idx = [sel]
    keep_feat = [features[sel]]
    if n_merge > 0 and len(rest):
        cid, centres = dpc_knn(features[rest], n_merge, min(knn_k, n_merge))
        keep_idx.append(rest[centres])
        keep_feat.append(merge_clusters(features[rest], cid, len(centres)))
    idx = torch.cat(keep_idx)
    feat = torch.cat(keep_feat)
    order = idx.argsort()
    return idx[order], feat[order]
