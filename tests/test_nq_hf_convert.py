import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_nq_workload  # noqa: E402
import nq_hf_to_simplified as conv  # noqa: E402
from test_nq import _example  # noqa: E402

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def _to_hf(simple: dict, dict_of_lists: bool = True) -> dict:
    """Simplified test example -> Hugging Face NQ row (default config schema)."""
    toks = simple["document_text"].split(" ")
    tok_rows = [{"token": t, "is_html": t.startswith("<") and t.endswith(">"),
                 "start_byte": 0, "end_byte": 0} for t in toks]
    cands = [{**c, "start_byte": 0, "end_byte": 0} for c in simple["long_answer_candidates"]]
    a = simple["annotations"][0]
    yn = {"NONE": -1, "NO": 0, "YES": 1}[a["yes_no_answer"]]
    sas = [{**s, "start_byte": 0, "end_byte": 0, "text": "x"} for s in a["short_answers"]]
    la = {**a["long_answer"], "start_byte": 0, "end_byte": 0}

    def dl(rows):  # list of dicts -> dict of lists
        keys = rows[0].keys() if rows else []
        return {k: [r[k] for r in rows] for k in keys}

    if dict_of_lists:
        tokens, cand_col = dl(tok_rows), dl(cands)
        ann_col = {"id": ["1"], "long_answer": [la], "short_answers": [dl(sas)], "yes_no_answer": [yn]}
    else:
        tokens, cand_col = tok_rows, cands
        ann_col = [{"id": "1", "long_answer": la, "short_answers": sas, "yes_no_answer": yn}]
    return {"id": str(simple["example_id"]),
            "document": {"html": "<html/>", "title": "Alpha Town", "url": simple["document_url"],
                         "tokens": tokens},
            "question": {"text": simple["question_text"], "tokens": simple["question_text"].split()},
            "long_answer_candidates": cand_col, "annotations": ann_col}


@pytest.mark.parametrize("dict_of_lists", [True, False])
def test_convert_row_matches_simplified(dict_of_lists):
    simple = _example(7, "100", "who founded alpha town", "John Smith", 0)
    out = conv.convert_row(_to_hf(simple, dict_of_lists))
    assert out["document_text"] == simple["document_text"]
    assert out["long_answer_candidates"] == simple["long_answer_candidates"]
    assert out["annotations"][0]["short_answers"] == simple["annotations"][0]["short_answers"]
    assert out["annotations"][0]["long_answer"] == simple["annotations"][0]["long_answer"]
    assert out["annotations"][0]["yes_no_answer"] == "NONE"
    assert out["example_id"] == "7"


def test_yes_no_mapping():
    simple = _example(8, "100", "is alpha town in florida", "Florida", 0, yes_no="YES")
    out = conv.convert_row(_to_hf(simple))
    assert out["annotations"][0]["yes_no_answer"] == "YES"


def test_parquet_end_to_end(tmp_path):
    exs = [_example(i, "100", q, a, p) for i, (q, a, p) in enumerate([
        ("who founded alpha town", "John Smith", 0),
        ("how long is the beta river", "120 km", 1),
        ("who is the mayor of alpha town", "Jane Doe", 2)])]
    d = tmp_path / "hf" / "default"
    d.mkdir(parents=True)
    for i, chunk in enumerate([exs[:2], exs[2:]]):
        pq.write_table(pa.Table.from_pylist([_to_hf(e) for e in chunk]), d / f"train-{i:05d}-of-00002.parquet")
    simple = tmp_path / "simplified.jsonl.gz"
    conv.main(["--inputs", str(d / "train-*.parquet"), "--out", str(simple), "--workers", "2"])
    with gzip.open(simple, "rt") as f:
        assert len(f.read().splitlines()) == 3
    out = tmp_path / "docs.jsonl"
    build_nq_workload.main(["--input", str(simple), "--out", str(out),
                            "--min-questions", "3", "--min-words", "1", "--max-words", "1000"])
    doc = json.loads(out.read_text().splitlines()[0])
    assert sorted(q["qid"] for q in doc["questions"]) == ["0", "1", "2"]
