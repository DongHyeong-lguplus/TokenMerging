"""Text-side dedup: drop serialized-DOM lines whose text the screenshot already shows.

The mirror of the patch-drop rule in overlap.py. A DOM line is *text-redundant* when its element
  - is a dense text element (overlap.is_text_element) whose full text is in the DOM prompt,
  - lies completely inside the screenshot crop (nothing cut off at the border),
  - is tall enough to be legible at the model's visual resolution (min_text_px),
  - is not protected: interactive elements (tag/role/inside a link) and action candidates keep their
    line (input_routing.yaml never_drop: interactive_bid_role; the candidate list is the action space),
  - and none of the screenshot cells it covers are dropped in the same condition.

`complement` picks one channel per redundant element: drop the cheaper copy, except that colored
text (visual_signal cells) always keeps the pixels, because the image then carries strictly more.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import overlap as O

INTERACTIVE_TAGS = ("a", "button", "input", "select", "textarea", "option", "label", "summary")
INTERACTIVE_ROLES = ("button", "link", "checkbox", "radio", "tab", "menuitem", "combobox", "textbox",
                     "option", "switch", "searchbox", "slider", "spinbutton", "listbox")


@dataclass
class Line:
    element: O.Element
    text: str          # the serialized line as it appears in the prompt
    n_tokens: int      # tokenizer length of text + newline


def is_protected(e: O.Element, candidate_bids: set[str]) -> bool:
    return (e.tag in INTERACTIVE_TAGS or e.role in INTERACTIVE_ROLES or e.in_link
            or e.bid in candidate_bids)


def owned_cells(e: O.Element, gh: int, gw: int, H: int, W: int, area_coverage: float) -> np.ndarray:
    """Flat indices of cells covered >= area_coverage by this element's bbox alone."""
    ys, xs = O.cell_edges(gh, H), O.cell_edges(gw, W)
    x, y, w, h = e.bbox
    ix = np.clip(np.minimum(xs[1:], x + w) - np.maximum(xs[:-1], x), 0, None)
    iy = np.clip(np.minimum(ys[1:], y + h) - np.maximum(ys[:-1], y), 0, None)
    cov = np.outer(iy / np.diff(ys), ix / np.diff(xs))
    return np.flatnonzero(cov.ravel() >= area_coverage)


def redundant_lines(lines: list[Line], p: O.JudgeParams, candidate_bids: set[str], W: int, H: int,
                    min_text_px: float) -> list[int]:
    out = []
    for i, ln in enumerate(lines):
        e = ln.element
        x, y, w, h = e.bbox
        if (O.is_text_element(e, p) and e.text_in_dom and not is_protected(e, candidate_bids)
                and x >= 0 and y >= 0 and x + w <= W and y + h <= H and h >= min_text_px):
            out.append(i)
    return out


def select_text_random(lines: list[Line], candidate_bids: set[str], n_tokens: int,
                       rng: np.random.Generator) -> list[int]:
    """Random unprotected lines until at least n_tokens are dropped (token-matched control)."""
    pool = [i for i, ln in enumerate(lines) if not is_protected(ln.element, candidate_bids)]
    out, tot = [], 0
    for i in rng.permutation(pool).tolist():
        if tot >= n_tokens:
            break
        out.append(i)
        tot += lines[i].n_tokens
    return sorted(out)


def complement(lines: list[Line], red: list[int], j: O.Judgment, H: int, W: int, p: O.JudgeParams):
    """Per redundant element keep exactly one channel. Returns (drop_line_idx, drop_cell_idx).

    Overlap cells not owned by a redundant line (e.g. text of protected elements) are dropped as in
    the patch-only rule, so every overlap cell ends up with its information in exactly one channel."""
    cat = j.category
    C = O.CATEGORIES
    drop_lines, keep_cells, drop_cells = [], set(), set(np.flatnonzero(j.mask("overlap")).tolist())
    for i in red:
        cells = owned_cells(lines[i].element, j.grid_h, j.grid_w, H, W, p.area_coverage)
        ov = [c for c in cells if cat[c] == C.index("overlap")]
        signal = any(cat[c] == C.index("visual_signal") for c in cells)
        if signal or len(ov) <= lines[i].n_tokens:
            drop_lines.append(i)            # pixels are cheaper (or richer): keep image, drop text
            keep_cells.update(cells.tolist())
        # else: text is cheaper -> keep the line, its overlap cells stay in drop_cells
    drop_cells -= keep_cells
    return sorted(drop_lines), np.array(sorted(drop_cells), dtype=np.int64)
