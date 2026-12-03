"""CPU tests for the overlap judgment rules (configs/input_routing.yaml screenshot)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wac.input import overlap as O  # noqa: E402

P = O.JudgeParams(area_coverage=0.9, always_keep_tags=("img", "svg", "canvas", "video"),
                  always_keep_roles=("dialog",), sat_threshold=0.25, val_threshold=0.2, sat_frac=0.02,
                  mismatch_std=30, icon_max_area=48 * 48, background_std=6)
CELL = 32


def page(h=4, w=8):
    return np.full((h * CELL, w * CELL, 3), 255, np.uint8)


def draw_text(img, x, y, w, h, color=(0, 0, 0)):
    img[y + 4:y + h - 4:3, x + 2:x + w - 2] = color  # stripes ~ glyph rows


def cat(j, i, k):
    return O.CATEGORIES[j.category[i * j.grid_w + k]]


def test_plain_text_in_dom_is_overlap_except_anchor():
    img = page()
    draw_text(img, 0, 0, 4 * CELL, 2 * CELL)
    e = O.Element("1", "p", (0, 0, 4 * CELL, 2 * CELL), "hello world, this is a paragraph of text", is_text_leaf=True, text_in_dom=True)
    j = O.judge(img, [e], 4, 8, P)
    assert cat(j, 0, 0) == "representative"          # top-left anchor kept
    assert cat(j, 0, 1) == "overlap" and cat(j, 1, 3) == "overlap"
    assert j.counts["overlap"] == 7


def test_text_truncated_in_dom_is_kept():
    img = page()
    draw_text(img, 0, 0, 4 * CELL, 2 * CELL)
    e = O.Element("1", "p", (0, 0, 4 * CELL, 2 * CELL), "long text that was truncated in the DOM", is_text_leaf=True, text_in_dom=False)
    j = O.judge(img, [e], 4, 8, P)
    assert j.counts["overlap"] == 0 and cat(j, 0, 1) == "text_not_in_dom"


def test_colored_text_is_visual_signal():
    img = page()
    draw_text(img, 0, 0, 4 * CELL, 2 * CELL, color=(220, 0, 0))  # red error message
    e = O.Element("1", "span", (0, 0, 4 * CELL, 2 * CELL), "Error: the card number is invalid", is_text_leaf=True, text_in_dom=True)
    j = O.judge(img, [e], 4, 8, P)
    assert j.counts["overlap"] == 0 and cat(j, 0, 1) == "visual_signal"


def test_img_always_kept_and_icon_kept():
    img = page()
    img[:, 4 * CELL:] = np.random.default_rng(0).integers(0, 255, (4 * CELL, 4 * CELL, 3))
    els = [O.Element("1", "img", (4 * CELL, 0, 4 * CELL, 4 * CELL), "", is_text_leaf=False),
           O.Element("2", "button", (0, 3 * CELL, 30, 30), "")]
    j = O.judge(img, els, 4, 8, P)
    assert all(cat(j, i, k) == "always_keep" for i in range(4) for k in range(4, 8))
    assert cat(j, 3, 0) == "always_keep"


def test_dom_screen_mismatch_is_visual_only():
    img = page()
    img[:2 * CELL, :4 * CELL] = np.random.default_rng(1).integers(0, 255, (2 * CELL, 4 * CELL, 3)).mean(-1, keepdims=True)
    e = O.Element("1", "div", (0, 0, 4 * CELL, 2 * CELL), "")  # no text, high variance (e.g. css background image)
    j = O.judge(img, [e], 4, 8, P)
    assert cat(j, 0, 0) == "visual_mismatch"


def test_count_matched_selections():
    img = page()
    draw_text(img, 0, 0, 8 * CELL, 2 * CELL)
    els = [O.Element("1", "p", (0, 0, 8 * CELL, 2 * CELL), "t" * 60, is_text_leaf=True, text_in_dom=True),
           O.Element("2", "img", (0, 3 * CELL, 2 * CELL, CELL), "")]
    j = O.judge(img, els, 4, 8, P)
    for r in (0.25, 0.5, 0.75, 1.0):
        s = O.select_overlap(j, r)
        c = len(s)
        assert set(O.CATEGORIES[j.category[i]] for i in s) <= {"overlap"}
        assert len(O.select_random(32, c, np.random.default_rng(0))) == c
        syn = O.select_synergy_first(j, c)
        assert len(syn) == c
        n_vis = j.mask(*O.VISUAL_ONLY).sum()
        assert j.mask(*O.VISUAL_ONLY)[syn].sum() == min(c, n_vis)   # visual-only first
        assert len(O.select_background_grid(j, c)) == c


def test_flat_colored_background_is_not_visual_signal():
    img = page()
    img[:, :] = (30, 90, 200)  # flat blue header, no text
    j = O.judge(img, [], 4, 8, P)
    assert j.counts["visual_signal"] == 0 and j.counts["background"] == 32


def test_sparse_text_container_is_not_text_coverage():
    """Big hero/banner div with a short caption must not make its whole bbox droppable."""
    img = page()
    img[:, :] = np.random.default_rng(2).integers(0, 255, img.shape)       # photo-like pixels
    e = O.Element("1", "div", (0, 0, 8 * CELL, 4 * CELL), "Go", is_text_leaf=True, text_in_dom=True)
    parent = O.Element("0", "body", (0, 0, 8 * CELL, 4 * CELL), "Go", n_desc=1)  # container: not mismatch
    j = O.judge(img, [e], 4, 8, P)
    assert j.counts["overlap"] == 0
    assert j.counts["visual_mismatch"] == 32
    j2 = O.judge(img, [parent], 4, 8, P)
    assert j2.counts["visual_mismatch"] == 0 and j2.counts["overlap"] == 0


def test_big_heading_and_short_table_cell_are_text():
    assert O.is_text_element(O.Element("h", "h2", (0, 0, 480, 40), "Truck rental that fits your budget", is_text_leaf=True), P)
    assert O.is_text_element(O.Element("d", "td", (0, 0, 40, 30), "16", is_text_leaf=True), P)
    assert not O.is_text_element(O.Element("m", "div", (0, 0, 1280, 70), "Menu", is_text_leaf=True), P)
    assert not O.is_text_element(O.Element("b", "div", (0, 0, 1280, 565), "Apply 20DIS Coupon Code", is_text_leaf=True), P)


def test_link_color_is_not_signal_when_link_aware():
    img = page()
    draw_text(img, 0, 0, 4 * CELL, 2 * CELL, color=(0, 0, 230))  # blue link text
    e = O.Element("1", "a", (0, 0, 4 * CELL, 2 * CELL), "Read more about this hotel and its rooms",
                  is_text_leaf=True, text_in_dom=True, in_link=True)
    j = O.judge(img, [e], 4, 8, P)
    assert cat(j, 0, 1) == "visual_signal"                       # default: blue counts as signal
    jl = O.judge(img, [e], 4, 8, O.JudgeParams(**{**P.__dict__, "link_color_in_dom": True}))
    assert cat(jl, 0, 1) == "overlap" and jl.counts["overlap"] == 7
    # red text that is not a link stays a signal under the link-aware rule
    e2 = O.Element("2", "span", e.bbox, e.text, is_text_leaf=True, text_in_dom=True, in_link=False)
    assert cat(O.judge(img, [e2], 4, 8, O.JudgeParams(**{**P.__dict__, "link_color_in_dom": True})), 0, 1) \
        == "visual_signal"


def test_select_budget_order_and_count():
    img = page()
    draw_text(img, 0, 0, 4 * CELL, 2 * CELL)
    img[3 * CELL:, 4 * CELL:] = np.random.default_rng(1).integers(0, 255, (CELL, 4 * CELL, 3))
    els = [O.Element("1", "p", (0, 0, 4 * CELL, 2 * CELL), "hello world, this is a paragraph of text",
                     is_text_leaf=True, text_in_dom=True),
           O.Element("2", "img", (4 * CELL, 3 * CELL, 4 * CELL, CELL), "")]
    j = O.judge(img, els, 4, 8, P)
    n_ov = j.counts["overlap"]
    for c in range(0, 33):
        s = O.select_budget(j, c)
        assert len(s) == c and len(np.unique(s)) == c
    s = O.select_budget(j, n_ov)
    assert set(s.tolist()) == set(np.flatnonzero(j.mask("overlap")).tolist())  # overlap goes first
    s = O.select_budget(j, 31)
    keep = np.setdiff1d(np.arange(32), s)
    assert O.CATEGORIES[j.category[keep[0]]] == "always_keep"                    # visual-only goes last
