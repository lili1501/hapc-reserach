"""Natural Questions (simplified format) -> HAPC shared-document workload.

Why NQ: its questions are real Google search queries, and each one is answered
from a Wikipedia page. Grouping questions by page gives a shared document with a
*real* popularity distribution over its sections (SQuAD questions were written
by crowdworkers reading the passage, so they rarely repeat).

Output document (one per Wikipedia page), same fields as our SQuAD documents:
    {
      "doc_id", "title", "oldid", "n_words",
      "text":        cleaned page text (HTML tags removed),
      "paragraphs":  [[start, end], ...] char spans of top-level blocks,
      "questions": [
        {"qid", "question", "answers": [str],
         "region":   index into "paragraphs" (the block holding the answer),
         "evidence": [start, end] char span of the answer sentence,
         "answer_spans": [[start, end], ...], "source_oldid", "same_revision"}
      ]
    }

Revisions: NQ examples about the same page can come from different page
revisions (the URL carries ``oldid``). We pick the most common revision of a
page as its canonical text and keep a question from another revision only if
its whole answer paragraph appears verbatim in the canonical text.

Simplified-format fields used: document_text, document_url, question_text,
example_id, long_answer_candidates[{start_token, end_token, top_level}],
annotations[{yes_no_answer, long_answer{start_token, end_token, candidate_index},
short_answers[{start_token, end_token}]}].
"""
from __future__ import annotations

import bisect
import html
import re
from collections import Counter
from urllib.parse import parse_qs, unquote, urlparse

_TAG = re.compile(r"^<[^<>]+>$")
_BLOCK_END = re.compile(r"^</(P|Li|Tr|Table|Ul|Ol|Dl|Dd|Dt|H[1-6]|Th|Caption)>$", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

DROP_REASONS = ("no_long_answer", "yes_no", "no_short_answer", "multi_span",
                "long_answer_not_paragraph", "answer_too_long", "empty_answer")


def parse_url(url: str) -> tuple[str, str]:
    """'https://en.wikipedia.org//w/index.php?title=Email_marketing&amp;oldid=81407' -> (title, oldid)."""
    q = parse_qs(urlparse(html.unescape(url)).query)
    title = unquote(q.get("title", [""])[0]).replace("_", " ").strip()
    oldid = q.get("oldid", [""])[0]
    if not title:  # fall back to /wiki/Title
        path = urlparse(html.unescape(url)).path
        title = unquote(path.rsplit("/", 1)[-1]).replace("_", " ").strip()
    return title, oldid


class CleanDoc:
    """Document text with HTML tag tokens removed, plus token -> char offsets."""

    def __init__(self, document_text: str):
        self.tokens = document_text.split(" ")
        parts: list[str] = []
        self.tok_start: list[int] = []
        self.tok_end: list[int] = []
        pos = 0
        need_space = False
        n_words = 0
        for tok in self.tokens:
            if _TAG.match(tok):
                if _BLOCK_END.match(tok) and parts and parts[-1] != "\n":
                    parts.append("\n")
                    pos += 1
                    need_space = False
                self.tok_start.append(pos)
                self.tok_end.append(pos)
                continue
            if need_space:
                parts.append(" ")
                pos += 1
            self.tok_start.append(pos)
            parts.append(tok)
            pos += len(tok)
            self.tok_end.append(pos)
            need_space = True
            n_words += 1
        self.text = "".join(parts)
        self.n_words = n_words

    def span(self, start_token: int, end_token: int) -> tuple[int, int]:
        """Char span of tokens [start_token, end_token) (end exclusive, like NQ)."""
        s, e = None, None
        for t in range(start_token, min(end_token, len(self.tokens))):
            if self.tok_end[t] > self.tok_start[t]:
                if s is None:
                    s = self.tok_start[t]
                e = self.tok_end[t]
        if s is None:
            return self.tok_start[min(start_token, len(self.tokens) - 1)], self.tok_start[min(start_token, len(self.tokens) - 1)]
        return s, e

    def is_paragraph(self, start_token: int) -> bool:
        return 0 <= start_token < len(self.tokens) and self.tokens[start_token].lower() == "<p>"


def format_question(q: str) -> str:
    q = q.strip()
    if not q:
        return q
    q = q[0].upper() + q[1:]
    return q if q.endswith("?") else q + "?"


def sentence_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Span of the sentence(s) of ``text`` that contain [start, end)."""
    bounds = [0] + [m.end() for m in _SENT_SPLIT.finditer(text)] + [len(text) + 1]
    i = bisect.bisect_right(bounds, start) - 1
    j = bisect.bisect_right(bounds, max(start, end - 1)) - 1
    s = bounds[i]
    e = bounds[j + 1] if j + 1 < len(bounds) else len(text)
    sent = text[s:min(e, len(text))]
    return s, s + len(sent.rstrip())


def document_view(ex: dict, doc: CleanDoc | None = None) -> dict:
    """Canonical-document fields: cleaned text + top-level block spans."""
    doc = doc or CleanDoc(ex["document_text"])
    spans = []
    for c in ex.get("long_answer_candidates", []):
        if c.get("top_level", True):
            s, e = doc.span(c["start_token"], c["end_token"])
            if e > s:
                spans.append([s, e])
    spans.sort()
    return {"text": doc.text, "paragraphs": spans, "n_words": doc.n_words}


def usable_question(ex: dict, doc: CleanDoc | None = None, paragraph_only: bool = True,
                    keep_multi_span: bool = False, max_answer_words: int = 8):
    """Return (record, None) for a usable question, or (None, reason).

    record holds the question, its answer paragraph text, and answer / evidence
    spans *relative to that paragraph*, so it can be placed into another
    revision's text later.
    """
    anns = ex.get("annotations") or []
    if not anns:
        return None, "no_long_answer"
    a = anns[0]
    la = a.get("long_answer") or {}
    if la.get("candidate_index", -1) < 0 or la.get("start_token", -1) < 0:
        return None, "no_long_answer"
    if (a.get("yes_no_answer") or "NONE") != "NONE":
        return None, "yes_no"
    sas = a.get("short_answers") or []
    if not sas:
        return None, "no_short_answer"
    if len(sas) > 1 and not keep_multi_span:
        return None, "multi_span"
    doc = doc or CleanDoc(ex["document_text"])
    if paragraph_only and not doc.is_paragraph(la["start_token"]):
        return None, "long_answer_not_paragraph"
    ps, pe = doc.span(la["start_token"], la["end_token"])
    para = doc.text[ps:pe]
    answers, rel_spans = [], []
    for sa in sas:
        if sa["end_token"] - sa["start_token"] > max_answer_words:
            return None, "answer_too_long"
        s, e = doc.span(sa["start_token"], sa["end_token"])
        if e <= s or s < ps or e > pe:
            return None, "empty_answer"
        answers.append(doc.text[s:e])
        rel_spans.append([s - ps, e - ps])
    ev = sentence_span(para, min(s for s, _ in rel_spans), max(e for _, e in rel_spans))
    title, oldid = parse_url(ex["document_url"])
    rec = {
        "qid": str(ex.get("example_id", "")),
        "question": format_question(ex["question_text"]),
        "answers": sorted(set(answers)),
        "para_text": para,
        "rel_answer_spans": rel_spans,
        "rel_evidence": list(ev),
        "title": title,
        "oldid": oldid,
    }
    return rec, None


def quick_check(ex: dict, tokens: list[str], paragraph_only: bool = True,
                keep_multi_span: bool = False, max_answer_words: int = 8) -> str | None:
    """Cheap first-pass version of ``usable_question`` (no text cleaning).

    Returns None if the question looks usable, else the drop reason.
    """
    anns = ex.get("annotations") or []
    if not anns:
        return "no_long_answer"
    a = anns[0]
    la = a.get("long_answer") or {}
    if la.get("candidate_index", -1) < 0 or la.get("start_token", -1) < 0:
        return "no_long_answer"
    if (a.get("yes_no_answer") or "NONE") != "NONE":
        return "yes_no"
    sas = a.get("short_answers") or []
    if not sas:
        return "no_short_answer"
    if len(sas) > 1 and not keep_multi_span:
        return "multi_span"
    st = la["start_token"]
    if paragraph_only and not (0 <= st < len(tokens) and tokens[st].lower() == "<p>"):
        return "long_answer_not_paragraph"
    if any(sa["end_token"] - sa["start_token"] > max_answer_words for sa in sas):
        return "answer_too_long"
    return None


def count_words(tokens: list[str]) -> int:
    return sum(1 for t in tokens if not _TAG.match(t))


def place_question(rec: dict, canon: dict, sentence_fallback: bool = True) -> dict | None:
    """Locate a question in the canonical text; None if absent.

    First try the whole answer paragraph verbatim. If the paragraph was edited
    between revisions, fall back to the answer *sentence* verbatim (answer
    spans are shifted relative to that sentence). Sets ``placed_by``.
    """
    text = canon["text"]
    placed_by = "paragraph"
    off = text.find(rec["para_text"])
    ok = off >= 0 and all(text[off + s: off + e] in rec["answers"] for s, e in rec["rel_answer_spans"])
    if not ok and sentence_fallback:
        es, ee = rec["rel_evidence"]
        sent = rec["para_text"][es:ee]
        if len(sent.split()) >= 5:                       # too-short sentences match by accident
            pos = text.find(sent)
            if pos >= 0 and text.find(sent, pos + 1) < 0:  # unique match only
                off = pos - es                           # so that off + rel offsets land in place
                ok = all(text[off + s: off + e] in rec["answers"] for s, e in rec["rel_answer_spans"])
                placed_by = "sentence"
    if not ok:
        return None
    starts = [p[0] for p in canon["paragraphs"]]
    region = max(bisect.bisect_right(starts, off + rec["rel_evidence"][0]) - 1, 0)  # block holding the answer sentence
    return {
        "qid": rec["qid"],
        "question": rec["question"],
        "answers": rec["answers"],
        "region": region,
        "evidence": [off + rec["rel_evidence"][0], off + rec["rel_evidence"][1]],
        "answer_spans": [[off + s, off + e] for s, e in rec["rel_answer_spans"]],
        "source_oldid": rec["oldid"],
        "placed_by": placed_by,
    }


def canonical_oldid(rev_counts: Counter) -> str:
    """Most common revision; ties go to the newest (largest) oldid."""
    return max(rev_counts.items(), key=lambda kv: (kv[1], int(kv[0]) if kv[0].isdigit() else -1))[0]
