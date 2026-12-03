from wac.input import prune4web as W


def test_match_tiers_and_topn():
    kw = {"search": 40, "flight status": 30}
    f_text = W.element_fields("button", "Search", {})
    f_attr = W.element_fields("input", "", {"placeholder": "Search"})
    f_none = W.element_fields("div", "Hotels", {"class": "nav"})
    f_phrase = W.element_fields("a", "Check flight status now", {})
    s = [W.score(f, kw) for f in (f_text, f_attr, f_none, f_phrase)]
    assert s[0] > s[1] > 0 and s[2] == 0 and s[3] > 0
    assert W.top_n(s, 2) == [0, 3]


def test_parse_keywords():
    out = '<think>x</think><answer>{"keyword_weights": {"Search": 45, "box": 70}}</answer>'
    assert W.parse_keywords(out) == {"Search": 45.0, "box": 50.0}
    assert W.parse_keywords("garbage") == {}
