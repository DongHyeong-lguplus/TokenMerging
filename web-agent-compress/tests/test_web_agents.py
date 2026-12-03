from wac.input import web_agents as WA


def test_focus_parse_and_remove():
    keep = WA.focus_keep("<think>x</think>\n<answer>\n[(2,3), (5, 5)]\n</answer>")
    assert keep == [2, 3, 5]
    assert WA.focus_remove_lines(list("abcdef"), keep) == ["... pruned 1 lines ...", "b", "c",
                                                          "... pruned 1 lines ...", "e", "... pruned 1 lines ..."]
    assert WA.focus_keep("no answer") is None


def test_seeact_batches_and_options():
    b = WA.seeact_batches([(i, float(50 - i)) for i in range(50)])
    assert [len(x) for x in b] == [16, 17, 17] and b[0][0] == 49
    prompt, none = WA.seeact_referring(["x", "y"])
    assert none == "C" and "A. x\nB. y\nC. None of the other options" in prompt


def test_mindact_parse():
    assert WA.mindact_parse("Answer: C.\nAction: SELECT\nValue: Pickup") == ("C", "SELECT", "Pickup")
    assert WA.mindact_parse("garbage")[0] == "A"


def test_lcow_extraction():
    assert WA.lcow_extraction("<reasoning>r</reasoning><extraction> [12] button </extraction>") == "[12] button"
    assert WA.lcow_extraction("nothing") is None
