from collections import Counter
from pathlib import Path

from hapc.data import load_quality, load_squad, make_stream, split_history_future
from hapc.metrics import contains_answer, exact_match, f1, parse_choice
from hapc.synthetic import make_synthetic_document

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_squad_sample_loads_as_long_documents():
    docs = load_squad(SAMPLE / "squad_sample.json")
    assert docs and all(d.questions for d in docs)
    d = docs[0]
    assert d.n_regions > 1 and all(0 <= q.region < d.n_regions for q in d.questions)


def test_quality_sample_merges_writers_and_uses_zero_based_gold():
    docs = load_quality(SAMPLE / "quality_sample.jsonl")
    assert docs
    for d in docs:
        assert len({q.qid for q in d.questions}) == len(d.questions)
        assert all(q.gold in (0, 1, 2, 3) and len(q.options) == 4 for q in d.questions)


def test_streams():
    doc = load_squad(SAMPLE / "squad_sample.json")[0]
    ordered = make_stream(doc, "ordered")
    assert [q.region for q in ordered] == sorted(q.region for q in ordered)  # natural order drifts
    shuffled = make_stream(doc, "shuffled", seed=1)
    assert sorted(q.qid for q in shuffled) == sorted(q.qid for q in doc.questions)
    skewed = make_stream(doc, "skewed", n=60, seed=1, zipf_s=1.5)
    assert len({q.qid for q in skewed}) == 60  # no repeats
    top_share = Counter(q.region for q in skewed).most_common(1)[0][1] / 60
    uniform_share = max(Counter(q.region for q in doc.questions).values()) / len(doc.questions)
    assert top_share > uniform_share  # popular regions are over-represented
    hist, fut = split_history_future(shuffled, 10)
    assert len(fut) == 10 and not ({q.qid for q in hist} & {q.qid for q in fut})


def test_synthetic_answers_are_in_text_and_drift_happens():
    doc = make_synthetic_document(filler_sentences=400, n_questions=200, seed=3)
    for q in doc.questions[:20]:
        assert q.answers[0] in doc.text
    first = Counter(q.region for q in doc.questions[:100]).most_common(1)[0][0]
    second = Counter(q.region for q in doc.questions[100:]).most_common(1)[0][0]
    assert first != second or doc.n_regions == 1


def test_metrics():
    assert exact_match("The Eiffel Tower.", ["eiffel tower"]) == 1.0
    assert 0 < f1("tower in Paris", ["Eiffel Tower"]) < 1
    assert contains_answer("It is the Eiffel Tower, built in 1889.", ["Eiffel Tower"]) == 1.0
    assert parse_choice("The answer is 3.") == 2 and parse_choice("none") is None


def test_squad_evidence_spans_contain_the_answer():
    doc = load_squad(SAMPLE / "squad_sample.json")[0]
    for q in doc.questions:
        seg = " ".join(doc.text[a:b] for a, b in q.evidence)
        assert any(ans in seg for ans in q.answers)
