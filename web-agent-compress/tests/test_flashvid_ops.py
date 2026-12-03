"""CPU tests for the FlashVID port (src/wac/input/flashvid_ops.py)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wac.input import flashvid_ops as F  # noqa: E402


def test_budget_and_merge():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 16, generator=g)
    attn = torch.rand(200, generator=g)
    for budget in (1, 10, 50, 199):
        idx, feat = F.flashvid_single(x, attn, budget, alpha=0.7)
        assert len(idx) == budget == len(set(idx.tolist())) and feat.shape == (budget, 16)
        assert (idx[1:] > idx[:-1]).all()
    idx, feat = F.flashvid_single(x, attn, 300)
    assert len(idx) == 200 and torch.equal(feat, x)


def test_dpc_knn_merges_duplicates():
    g = torch.Generator().manual_seed(1)
    a = torch.zeros(5, 4) + 0.01 * torch.randn(5, 4, generator=g)
    b = torch.ones(5, 4) * 10 + 0.01 * torch.randn(5, 4, generator=g)
    x = torch.cat([a, b])
    cid, centres = F.dpc_knn(x, 2, k=3)
    assert len(set(cid[:5].tolist())) == 1 and len(set(cid[5:].tolist())) == 1 and cid[0] != cid[5]
    m = F.merge_clusters(x, cid, 2)
    assert torch.allclose(m[cid[0]], a.mean(0), atol=1e-5) and torch.allclose(m[cid[5]], b.mean(0), atol=1e-5)
    assert all(cid[c] == i for i, c in enumerate(centres.tolist()))
