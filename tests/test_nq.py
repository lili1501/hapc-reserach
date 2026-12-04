import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from hapc.nq import CleanDoc, parse_url, sentence_span, usable_question  # noqa: E402

PARAS = [
    "Alpha Town is a city in Florida . It was founded in 1901 by John Smith .",
    "The river Beta flows through the town . Its length is 120 km .",
    "The mayor of Alpha Town is Jane Doe . She was elected in 2019 .",
]


def _doc_text(paras, extra_table=True):
    toks, cands = [], []
    for p in paras:
        start = len(toks)
        toks += ["<P>"] + p.split(" ") + ["</P>"]
        cands.append({"start_token": start, "end_token": len(toks), "top_level": True})
    if extra_table:
        start = len(toks)
        toks += ["<Table>", "<Tr>", "<Td>", "Population", "</Td>", "<Td>", "50,000", "</Td>", "</Tr>", "</Table>"]
        cands.append({"start_token": start, "end_token": len(toks), "top_level": True})
    return " ".join(toks), cands


def _find(tokens, phrase, after=0):
    ph = phrase.split(" ")
    for i in range(after, len(tokens) - len(ph) + 1):
        if tokens[i:i + len(ph)] == ph:
            return i, i + len(ph)
    raise ValueError(phrase)


def _example(eid, oldid, question, answer, para_idx, paras=PARAS, table=False, yes_no="NONE"):
    text, cands = _doc_text(paras)
    tokens = text.split(" ")
    if table:
        ci = len(cands) - 1
        s, e = _find(tokens, "50,000")
    else:
        ci = para_idx
        s, e = _find(tokens, answer, cands[ci]["start_token"])
    c = cands[ci]
    return {
        "example_id": eid,
        "document_url": f"https://en.wikipedia.org//w/index.php?title=Alpha_Town&amp;oldid={oldid}",
        "document_text": text,
        "question_text": question,
        "long_answer_candidates": cands,
        "annotations": [{"yes_no_answer": yes_no,
                         "long_answer": {"start_token": c["start_token"], "end_token": c["end_token"],
                                         "candidate_index": ci},
                         "short_answers": [{"start_token": s, "end_token": e}]}],
    }


def test_parse_url():
    assert parse_url("https://en.wikipedia.org//w/index.php?title=Email_marketing&amp;oldid=814079719") \
        == ("Email marketing", "814079719")


def test_clean_doc_and_spans():
    text, cands = _doc_text(PARAS)
    d = CleanDoc(text)
    assert "<P>" not in d.text and "Alpha Town is a city" in d.text
    s, e = d.span(cands[1]["start_token"], cands[1]["end_token"])
    assert d.text[s:e] == PARAS[1]


def test_sentence_span():
    p = PARAS[0]
    i = p.index("1901")
    s, e = sentence_span(p, i, i + 4)
    assert p[s:e] == "It was founded in 1901 by John Smith ."


def test_usable_question_and_drops():
    rec, why = usable_question(_example(1, "100", "who founded alpha town", "John Smith", 0))
    assert why is None and rec["answers"] == ["John Smith"]
    assert rec["question"] == "Who founded alpha town?"
    assert rec["para_text"][slice(*rec["rel_evidence"])] == "It was founded in 1901 by John Smith ."
    _, why = usable_question(_example(2, "100", "population of alpha town", None, 0, table=True))
    assert why == "long_answer_not_paragraph"
    _, why = usable_question(_example(3, "100", "is alpha town in florida", "Florida", 0, yes_no="YES"))
    assert why == "yes_no"


def test_build_end_to_end(tmp_path):
    import build_nq_workload

    exs = [
        _example(1, "100", "who founded alpha town", "John Smith", 0),
        _example(2, "100", "when was alpha town founded", "1901", 0),
        _example(3, "100", "how long is the beta river", "120 km", 1),
        _example(4, "100", "who is the mayor of alpha town", "Jane Doe", 2),
        _example(5, "100", "population of alpha town", None, 0, table=True),     # dropped (table)
        # another revision: paragraph 0 unchanged, paragraph 2 edited
        _example(6, "90", "who started alpha town", "John Smith", 0,
                 paras=[PARAS[0], PARAS[1], "The mayor is Bob Roe . He was elected in 2015 ."]),
        _example(7, "90", "who is the mayor", "Bob Roe", 2,
                 paras=[PARAS[0], PARAS[1], "The mayor is Bob Roe . He was elected in 2015 ."]),  # not found
    ]
    inp = tmp_path / "nq.jsonl.gz"
    with gzip.open(inp, "wt") as f:
        for ex in exs:
            f.write(json.dumps(ex) + "\n")
    out = tmp_path / "docs.jsonl"
    build_nq_workload.main(["--input", str(inp), "--out", str(out),
                            "--min-questions", "3", "--min-words", "1", "--max-words", "1000"])
    docs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(docs) == 1
    d = docs[0]
    assert d["oldid"] == "100" and d["title"] == "Alpha Town"
    qids = sorted(q["qid"] for q in d["questions"])
    assert qids == ["1", "2", "3", "4", "6"]
    for q in d["questions"]:
        for s, e in q["answer_spans"]:
            assert d["text"][s:e] in q["answers"]
        s, e = q["evidence"]
        assert any(a in d["text"][s:e] for a in q["answers"])
        ps, pe = d["paragraphs"][q["region"]]
        assert ps <= s and e <= pe
    by = {q["qid"]: q for q in d["questions"]}
    assert by["1"]["evidence"] == by["6"]["evidence"]          # same sentence, other revision
    assert by["1"]["evidence"] == by["2"]["evidence"]
    assert by["3"]["region"] == 1 and by["4"]["region"] == 2
    stats = json.loads((tmp_path / "docs.jsonl.stats.json").read_text())
    assert stats["questions_dropped_other_revision_not_found"] == 1
    assert stats["drop_reasons_pass1"]["long_answer_not_paragraph"] == 1


def test_sentence_fallback_recovers_edited_paragraph(tmp_path):
    import build_nq_workload
    edited = [PARAS[0], PARAS[1], "The mayor of Alpha Town is Jane Doe . She was re-elected twice ."]
    exs = [
        _example(1, "100", "who founded alpha town", "John Smith", 0),
        _example(2, "100", "how long is the beta river", "120 km", 1),
        _example(3, "100", "who is the mayor of alpha town", "Jane Doe", 2),
        # other revision: paragraph 2 edited, but the answer sentence is unchanged
        _example(4, "90", "who is alpha town mayor", "Jane Doe", 2, paras=edited),
    ]
    inp = tmp_path / "nq.jsonl.gz"
    with gzip.open(inp, "wt") as f:
        for ex in exs:
            f.write(json.dumps(ex) + "\n")
    for strict, expect in [(True, 3), (False, 4)]:
        out = tmp_path / f"docs_{strict}.jsonl"
        args = ["--input", str(inp), "--out", str(out), "--min-questions", "3",
                "--min-words", "1", "--max-words", "1000"] + (["--strict-revisions"] if strict else [])
        build_nq_workload.main(args)
        d = json.loads(out.read_text().splitlines()[0])
        assert len(d["questions"]) == expect
        if not strict:
            by = {q["qid"]: q for q in d["questions"]}
            assert by["4"]["placed_by"] == "sentence"
            assert by["4"]["evidence"] == by["3"]["evidence"] and by["4"]["region"] == 2
            s_, e_ = by["4"]["answer_spans"][0]
            assert d["text"][s_:e_] == "Jane Doe"
