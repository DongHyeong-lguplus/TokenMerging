"""DOM/screenshot overlap judgment for visual-token (merged patch) dropping.

Implements configs/input_routing.yaml `screenshot` rules on one viewport crop:

* area     : >= `area_coverage` of the cell lies inside bboxes of text elements
* content  : those elements' full text is present in the serialized DOM prompt
* visual   : no visual signal in the cell (light method: color distribution)
* always_keep / dom_screen_mismatch / representative_patch_per_text_block

A "cell" is one LLM visual token, i.e. one merged (patch_size * merge_size)^2 block
of the resized image, mapped back to crop pixel coordinates.

Each cell gets exactly one category (first match wins):
  always_keep       : intersects img/svg/canvas/video/dialog/tooltip/icon element
  visual_mismatch   : element with empty text but high pixel variance (visual-only)
  visual_signal     : saturated colors present (red error text, highlighted row, ...)
  representative    : top-left cell of a text block (kept as anchor)
  overlap           : all three drop conditions hold -> droppable
  text_not_in_dom   : area condition holds only if text missing from DOM is counted
  background        : (almost) no element coverage and low pixel variance
  other             : everything else (partial text coverage, mixed content)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CATEGORIES = ["always_keep", "visual_mismatch", "visual_signal", "representative", "overlap",
              "text_not_in_dom", "background", "other"]
VISUAL_ONLY = ("always_keep", "visual_mismatch", "visual_signal")


@dataclass
class Element:
    bid: str
    tag: str
    bbox: tuple[float, float, float, float]  # x, y, w, h in crop pixel coords
    text: str
    role: str = ""
    is_text_leaf: bool = False
    text_in_dom: bool = False  # full text present in serialized DOM prompt
    n_desc: int = 0            # number of descendant elements (with bbox) inside the viewport
    in_link: bool = False      # element is <a> or has an <a> ancestor (link role is in the DOM text)


@dataclass
class JudgeParams:
    area_coverage: float                    # input_routing.yaml drop_patch_if_all area threshold
    always_keep_tags: tuple[str, ...]
    always_keep_roles: tuple[str, ...]
    sat_threshold: float                    # HSV saturation for a "colored" pixel
    val_threshold: float                    # HSV value floor (ignore near-black)
    sat_frac: float                         # fraction of colored pixels => visual signal
    mismatch_std: float                     # pixel std (0-255 gray) => visual content without text
    icon_max_area: float                    # px^2; text-less interactive element below => icon
    background_std: float                   # pixel std below => flat background
    # text-element density: est. text area = len(text) * (char_aspect*hl) * hl, hl = min(bbox h, max_line_px);
    # bbox area > density_slack * est => sparse container (hero/banner/panel), not a text element
    max_line_px: float = 48.0
    char_aspect: float = 0.6
    density_slack: float = 3.0
    min_keep_overlap: float = 0.1           # fraction of cell overlapping a keep element
    # role-aware signal: color of link text is already encoded in the DOM (inside <a>) -> not a visual signal
    link_color_in_dom: bool = False
    icon_tags: tuple[str, ...] = ("a", "button", "i", "span", "svg", "img", "label", "div", "li")


@dataclass
class Judgment:
    grid_h: int
    grid_w: int
    category: np.ndarray                     # (grid_h*grid_w,) int index into CATEGORIES
    coverage_dom: np.ndarray                 # text coverage counting only text present in DOM
    coverage_any: np.ndarray                 # text coverage counting all text elements
    cell_std: np.ndarray
    cell_sat: np.ndarray
    counts: dict = field(default_factory=dict)

    def mask(self, *cats: str) -> np.ndarray:
        idx = [CATEGORIES.index(c) for c in cats]
        return np.isin(self.category, idx)


def _rasterize(boxes, H, W) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    for x, y, w, h in boxes:
        x0, y0 = max(int(np.floor(x)), 0), max(int(np.floor(y)), 0)
        x1, y1 = min(int(np.ceil(x + w)), W), min(int(np.ceil(y + h)), H)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
    return m


def cell_edges(n_cells: int, size_px: int) -> np.ndarray:
    return np.round(np.linspace(0, size_px, n_cells + 1)).astype(int)


def _cell_sum(a: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Sum of a (H, W) array over each grid cell -> (gh, gw)."""
    return np.add.reduceat(np.add.reduceat(a, ys[:-1], axis=0), xs[:-1], axis=1)


def is_text_element(e: Element, p: JudgeParams) -> bool:
    """Text leaf whose bbox is dense enough in characters to be "covered by text" (not a big container)."""
    if not (e.is_text_leaf and e.text):
        return False
    hl = min(e.bbox[3], p.max_line_px)
    est = len(e.text) * (p.char_aspect * hl) * hl
    return e.bbox[2] * e.bbox[3] <= p.density_slack * est


def judge(img: np.ndarray, elements: list[Element], grid_h: int, grid_w: int, p: JudgeParams) -> Judgment:
    """img: (H, W, 3) uint8 crop that was fed to the processor (resize maps cells linearly)."""
    H, W, _ = img.shape
    ys, xs = cell_edges(grid_h, H), cell_edges(grid_w, W)
    area = np.outer(np.diff(ys), np.diff(xs)).astype(np.float64)
    r, g, b = (img[..., c].astype(np.int32) for c in range(3))   # per-channel planes (fast vs axis=-1 reduce)
    gray = (r + g + b) / 3.0
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    # HSV saturation (mx-mn)/mx > t  <=>  mx-mn > t*mx ; value mx/255 > v
    colored = (((mx - mn) > p.sat_threshold * mx) & (mx > p.val_threshold * 255)).astype(np.float64)

    text_el = [e for e in elements if is_text_element(e, p)]
    m_dom = _rasterize([e.bbox for e in text_el if e.text_in_dom], H, W)
    m_any = _rasterize([e.bbox for e in text_el], H, W)
    m_elem = _rasterize([e.bbox for e in elements], H, W)
    m_link = (_rasterize([e.bbox for e in text_el if e.text_in_dom and e.in_link], H, W)
              if p.link_color_in_dom else None)

    # summed-area tables on a stride-4 subsample of gray (keeps pixel variance, unlike mean pooling)
    DS = 4
    gs = gray[::DS, ::DS]
    I1 = np.pad(gs.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    I2 = np.pad((gs * gs).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def box_std(x0, y0, x1, y1):
        x0, y0 = min(x0 // DS, gs.shape[1] - 1), min(y0 // DS, gs.shape[0] - 1)
        x1, y1 = max(min(x1 // DS, gs.shape[1]), x0 + 1), max(min(y1 // DS, gs.shape[0]), y0 + 1)
        n = (x1 - x0) * (y1 - y0)
        a = I1[y1, x1] - I1[y0, x1] - I1[y1, x0] + I1[y0, x0]
        b = I2[y1, x1] - I2[y0, x1] - I2[y1, x0] + I2[y0, x0]
        return np.sqrt(max(b / n - (a / n) ** 2, 0.0))

    keep_boxes, mismatch_boxes = [], []
    for e in elements:
        x, y, w, h = e.bbox
        if e.tag in p.always_keep_tags or e.role in p.always_keep_roles:
            keep_boxes.append(e.bbox)
            continue
        if is_text_element(e, p):
            continue
        if not e.text and e.tag in p.icon_tags and 0 < w * h <= p.icon_max_area:
            keep_boxes.append(e.bbox)            # icon_without_text
            continue
        # empty or sparse DOM text but rich pixels -> visual-only (dom_screen_mismatch).
        # Only for elements without descendant elements: in a container the children explain the pixels.
        if e.n_desc > 0:
            continue
        x0, y0 = max(int(x), 0), max(int(y), 0)
        x1, y1 = min(int(x + w), W), min(int(y + h), H)
        if x1 > x0 and y1 > y0 and box_std(x0, y0, x1, y1) > p.mismatch_std:
            mismatch_boxes.append(e.bbox)
    m_keep = _rasterize(keep_boxes, H, W)
    m_mis = _rasterize(mismatch_boxes, H, W)

    rep = np.zeros((grid_h, grid_w), dtype=bool)
    for e in text_el:
        if e.text_in_dom:
            cx = min(max(e.bbox[0], 0), W - 1)
            cy = min(max(e.bbox[1], 0), H - 1)
            rep[np.searchsorted(ys, cy, side="right") - 1, np.searchsorted(xs, cx, side="right") - 1] = True

    cov_dom = _cell_sum(m_dom.astype(np.float64), ys, xs) / area
    cov_any = _cell_sum(m_any.astype(np.float64), ys, xs) / area
    f_keep = _cell_sum(m_keep.astype(np.float64), ys, xs) / area
    f_mis = _cell_sum(m_mis.astype(np.float64), ys, xs) / area
    f_elem = _cell_sum(m_elem.astype(np.float64), ys, xs) / area
    s1, s2 = _cell_sum(gray, ys, xs), _cell_sum(gray * gray, ys, xs)
    cstd = np.sqrt(np.maximum(s2 / area - (s1 / area) ** 2, 0))
    csat = _cell_sum(colored, ys, xs) / area
    link_cell = (_cell_sum(m_link.astype(np.float64), ys, xs) / area >= p.area_coverage
                 if m_link is not None else np.zeros_like(csat, dtype=bool))

    C = {c: i for i, c in enumerate(CATEGORIES)}
    flat = cstd < p.background_std
    rules = [  # first match wins (np.select order)
        ("always_keep", f_keep > p.min_keep_overlap),
        ("visual_mismatch", (f_mis > p.min_keep_overlap) & (cov_any < p.area_coverage)),
        # colored text / background behind text / colored detail; a flat color fill is background
        ("visual_signal", (csat > p.sat_frac) & ((cov_any >= p.area_coverage) | ~flat) & ~link_cell),
        ("representative", rep),
        ("overlap", cov_dom >= p.area_coverage),
        ("text_not_in_dom", cov_any >= p.area_coverage),
        ("background", flat & ((f_elem < p.min_keep_overlap) | (cov_any == 0))),
    ]
    cat = np.select([m for _, m in rules], [C[c] for c, _ in rules], default=C["other"]).ravel().astype(np.int64)
    counts = {c: int((cat == C[c]).sum()) for c in CATEGORIES}
    return Judgment(grid_h, grid_w, cat, cov_dom.ravel(), cov_any.ravel(), cstd.ravel(), csat.ravel(), counts)


# ---------------------------------------------------------------- selection rules

def select_overlap(j: Judgment, ratio: float) -> np.ndarray:
    """Drop `ratio` of overlap cells, highest DOM coverage first (ties: raster order)."""
    idx = np.flatnonzero(j.mask("overlap"))
    order = idx[np.lexsort((idx, -j.coverage_dom[idx]))]
    return np.sort(order[: int(round(ratio * len(idx)))])


def select_random(n_cells: int, count: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(n_cells, size=count, replace=False))


def select_synergy_first(j: Judgment, count: int) -> np.ndarray:
    """Reverse condition: drop visual-only cells first, then 'other', then the rest (raster order)."""
    tiers = [j.mask(*VISUAL_ONLY), j.mask("other"), j.mask("text_not_in_dom"),
             j.mask("background"), j.mask("representative"), j.mask("overlap")]
    out = []
    for t in tiers:
        out.extend(np.flatnonzero(t).tolist())
        if len(out) >= count:
            break
    return np.sort(np.array(out[:count], dtype=np.int64))


def select_background_grid(j: Judgment, count: int) -> np.ndarray:
    """GUIPruner-SSP-inspired (re-implemented from the paper description, no official code):
    drop flat background tokens first while keeping the survivors uniformly spread over the grid,
    then the lowest-variance remaining tokens."""
    bg = np.flatnonzero(j.mask("background"))
    if count <= len(bg):
        # choose `count` evenly spaced background tokens -> remaining background stays grid-like
        pick = bg[np.unique(np.round(np.linspace(0, len(bg) - 1, count)).astype(int))]
        if len(pick) < count:  # rounding collisions
            rest = np.setdiff1d(bg, pick)
            pick = np.concatenate([pick, rest[: count - len(pick)]])
        return np.sort(pick)
    rest = np.setdiff1d(np.arange(len(j.category)), bg)
    rest = rest[np.argsort(j.cell_std[rest], kind="stable")]
    return np.sort(np.concatenate([bg, rest[: count - len(bg)]]))


BUDGET_TIERS = ["overlap", "background", "other", "text_not_in_dom", "representative",
                "visual_signal", "visual_mismatch", "always_keep"]


def select_budget(j: Judgment, count: int) -> np.ndarray:
    """Fixed budget (drop `count` of all visual tokens), ours: redundant-with-DOM first, then layout
    background (evenly spaced, so the survivors keep a grid), then the rest; visual-only cells last."""
    out: list[int] = []
    for t in BUDGET_TIERS:
        need = count - len(out)
        if need <= 0:
            break
        idx = np.flatnonzero(j.mask(t))
        if t == "overlap":
            idx = idx[np.lexsort((idx, -j.coverage_dom[idx]))]
        elif t == "background" and need < len(idx):
            pick = np.unique(np.round(np.linspace(0, len(idx) - 1, need)).astype(int))
            idx = np.concatenate([idx[pick], np.setdiff1d(idx, idx[pick])])
        elif t in ("other", "text_not_in_dom"):
            idx = idx[np.argsort(j.cell_std[idx], kind="stable")]
        out.extend(idx[:need].tolist())
    return np.sort(np.array(out, dtype=np.int64))


def page_type(elements: list[Element], crop_area: float, img_area_frac: float, min_table_cells: int,
              min_form_fields: int) -> str:
    """Heuristic page type of the viewport: image > table > form > body (본문)."""
    img = sum(e.bbox[2] * e.bbox[3] for e in elements if e.tag in ("img", "svg", "canvas", "video"))
    if img / crop_area >= img_area_frac:
        return "image"
    if sum(e.tag in ("td", "th") for e in elements) >= min_table_cells:
        return "table"
    if sum(e.tag in ("input", "select", "textarea") for e in elements) >= min_form_fields:
        return "form"
    return "body"
