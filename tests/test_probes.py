from hapc.probes import PROBE_SETS, SELF_PROMPT, parse_generated_questions


def test_probe_sets_shapes():
    assert len(PROBE_SETS["generic"]) == 10 and len(PROBE_SETS["generic_b"]) == 10
    assert len(PROBE_SETS["task"]) == 1
    assert set(PROBE_SETS["generic"]).isdisjoint(PROBE_SETS["generic_b"])
    assert "{k}" in SELF_PROMPT


def test_parse_numbered_and_bulleted():
    text = ("Here are some questions:\n1. When did the statue arrive in New York?\n2) Who designed the statue?\n"
            "- What is the statue made of?\n* Who designed the statue?\nQ5: How tall is it? (in feet)\nThanks!")
    qs, n = parse_generated_questions(text, 5)
    assert n == 4 and len(qs) == 5
    assert qs[0] == "When did the statue arrive in New York?"
    assert qs[3] == "How tall is it?"
    assert qs[4] == PROBE_SETS["generic"][0]       # padded from the generic set


def test_parse_drops_short_and_non_questions():
    qs, n = parse_generated_questions("Yes?\nThis is a statement.\nWho built it first?", 3)
    assert n == 1 and qs[0] == "Who built it first?" and len(qs) == 3
