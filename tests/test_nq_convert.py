import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_nq_workload  # noqa: E402
import nq_full_to_simplified as conv  # noqa: E402
from test_nq import PARAS, _example  # noqa: E402


def _to_full(simple: dict) -> dict:
    """Turn a simplified test example back into full NQ format (with byte offsets)."""
    toks = simple["document_text"].split(" ")
    doc_tokens, b = [], 0
    for t in toks:
        doc_tokens.append({"token": t, "start_byte": b, "end_byte": b + len(t),
                           "html_token": t.startswith("<") and t.endswith(">")})
        b += len(t) + 1
    add_b = lambda s: {**s, "start_byte": 0, "end_byte": 0}  # noqa: E731
    anns = [{**a, "long_answer": add_b(a["long_answer"]),
             "short_answers": [add_b(s) for s in a["short_answers"]], "annotation_id": 1}
            for a in simple["annotations"]]
    return {"example_id": simple["example_id"], "document_url": simple["document_url"],
            "question_text": simple["question_text"], "document_title": "Alpha Town",
            "document_html": "<html>...</html>", "document_tokens": doc_tokens,
            "long_answer_candidates": [add_b(c) for c in simple["long_answer_candidates"]],
            "annotations": anns}


def test_simplify_matches_simplified_format():
    simple = _example(1, "100", "who founded alpha town", "John Smith", 0)
    out = conv.simplify_example(_to_full(simple))
    assert out["document_text"] == simple["document_text"]
    assert out["annotations"][0]["short_answers"] == simple["annotations"][0]["short_answers"]
    assert "start_byte" not in out["long_answer_candidates"][0]


def test_spaces_in_tokens_become_underscores():
    full = _to_full(_example(1, "100", "who founded alpha town", "John Smith", 0))
    full["document_tokens"][1]["token"] = "New York"
    out = conv.simplify_example(full)
    assert out["document_text"].split(" ")[1] == "New_York"


def test_convert_then_build(tmp_path):
    exs = [_example(i, "100", q, a, p) for i, (q, a, p) in enumerate([
        ("who founded alpha town", "John Smith", 0),
        ("how long is the beta river", "120 km", 1),
        ("who is the mayor of alpha town", "Jane Doe", 2)])]
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    for shard, chunk in enumerate([exs[:2], exs[2:]]):
        with gzip.open(full_dir / f"nq-train-{shard:02d}.jsonl.gz", "wt") as f:
            for ex in chunk:
                f.write(json.dumps(_to_full(ex)) + "\n")
    simple = tmp_path / "simplified.jsonl.gz"
    conv.main(["--inputs", str(full_dir / "nq-train-*.jsonl.gz"), "--out", str(simple), "--workers", "2"])
    with gzip.open(simple, "rt") as f:
        assert len(f.read().splitlines()) == 3
    out = tmp_path / "docs.jsonl"
    build_nq_workload.main(["--input", str(simple), "--out", str(out),
                            "--min-questions", "3", "--min-words", "1", "--max-words", "1000"])
    doc = json.loads(out.read_text().splitlines()[0])
    assert len(doc["questions"]) == 3 and doc["text"].startswith(PARAS[0].split(" .")[0])
