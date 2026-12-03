"""CPU tests for the text-side dedup rules (src/wac/input/textdedup.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_overlap import CELL, P, draw_text, page  # noqa: E402
from wac.input import overlap as O  # noqa: E402
from wac.input import textdedup as T  # noqa: E402

TXT = "hello world, this is a paragraph of text"


def setup():
    img = page()
    draw_text(img, 0, 0, 4 * CELL, 2 * CELL)                                  # black paragraph
    draw_text(img, 4 * CELL, 2 * CELL, 4 * CELL, 2 * CELL, color=(220, 0, 0))  # red message
    els = [O.Element("1", "p", (0, 0, 4 * CELL, 2 * CELL), TXT, is_text_leaf=True, text_in_dom=True),
           O.Element("2", "span", (4 * CELL, 2 * CELL, 4 * CELL, 2 * CELL), "Error: card number invalid now",
                     is_text_leaf=True, text_in_dom=True),
           O.Element("3", "button", (0, 3 * CELL, 2 * CELL, CELL), "Submit order", is_text_leaf=True,
                     text_in_dom=True),
           O.Element("4", "p", (6 * CELL, -10, 2 * CELL, CELL), "cut at the top border", is_text_leaf=True,
                     text_in_dom=True),
           O.Element("5", "span", (0, 2 * CELL, 4 * CELL, 8), "tiny footnote text here ok", is_text_leaf=True,
                     text_in_dom=True)]
    lines = [T.Line(e, f"[{e.bid}] <{e.tag}> {e.text}", n) for e, n in zip(els, [10, 8, 4, 6, 6])]
    return img, els, lines


def test_redundant_lines_rules():
    img, els, lines = setup()
    red = T.redundant_lines(lines, P, candidate_bids=set(), W=img.shape[1], H=img.shape[0], min_text_px=10)
    assert red == [0, 1]          # button protected, border-cut and tiny text kept
    assert T.redundant_lines(lines, P, {"1"}, img.shape[1], img.shape[0], 10) == [1]   # candidate protected


def test_complement_keeps_one_channel():
    img, els, lines = setup()
    j = O.judge(img, els, 4, 8, P)
    red = T.redundant_lines(lines, P, set(), img.shape[1], img.shape[0], 10)
    dl, dc = T.complement(lines, red, j, img.shape[0], img.shape[1], P)
    assert 1 in dl                                   # red text: keep pixels, drop DOM text
    own0 = set(T.owned_cells(els[0], 4, 8, img.shape[0], img.shape[1], 0.9).tolist())
    if 0 in dl:                                      # line dropped -> none of its cells dropped
        assert not (own0 & set(dc.tolist()))
    else:                                            # line kept -> its overlap cells dropped
        assert set(np.flatnonzero(j.mask("overlap")).tolist()) & own0 <= set(dc.tolist())
    # paragraph: 7 overlap cells vs 10 tokens -> pixels cheaper, text dropped
    assert len(set(np.flatnonzero(j.mask("overlap")).tolist()) & own0) == 7 and 0 in dl
    # protected button keeps its line, so its overlap cell is dropped from the screenshot instead
    own_btn = set(T.owned_cells(els[2], 4, 8, img.shape[0], img.shape[1], 0.9).tolist())
    assert set(dc.tolist()) == set(np.flatnonzero(j.mask("overlap")).tolist()) & own_btn != set()


def test_text_random_never_drops_protected_and_matches_tokens():
    img, els, lines = setup()
    out = T.select_text_random(lines, {"4"}, 12, np.random.default_rng(0))
    assert 2 not in out and 3 not in out
    assert sum(lines[i].n_tokens for i in out) >= 12
