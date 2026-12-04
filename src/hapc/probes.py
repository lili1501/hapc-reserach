"""Probe questions: question-shaped signals used instead of real past questions.

Ablations showed that HAPC-Alloc's gain does not need real users: a few generic questions
give the same gain. These probe sets test how robust that is.

  generic    10 fixed, document-independent questions (set A, used in the first ablation)
  generic_b  10 different wordings of the same kinds of questions (set B, robustness to wording)
  task       one task description (TaskPress-style guide), used as a single probe
  self       questions the model writes itself about the document (no human templates)
"""
from __future__ import annotations

import re

PROBE_SETS = {
    "generic": [
        "What is this document mainly about?",
        "Who is the main person or group described?",
        "When did the main event happen?",
        "Where did it take place?",
        "How many are there?",
        "What is it called?",
        "Who created, founded or started it?",
        "Why is it important?",
        "What happened first?",
        "Which one is the largest or most important?",
    ],
    "generic_b": [
        "Give a one-line summary of this text.",
        "Which people or organizations are mentioned most?",
        "In what year or on what date did this occur?",
        "In which place or country is this set?",
        "What number or amount is given?",
        "What name is used for it?",
        "Who was responsible for making it?",
        "What is it best known for?",
        "What is the earliest event described?",
        "What is the biggest or best example mentioned?",
    ],
    "task": [
        "Answer short factual questions about this document: who, what, when, where, which, and how many.",
    ],
}

SELF_PROMPT = ("Write {k} short, different questions that a reader might ask about this document. "
               "Write one question per line and do not answer them.")

_PREFIX = re.compile(r"^\s*(?:[-*•]|\(?\d+[.):]|Q\d*[.:])\s*", re.I)


def parse_generated_questions(text: str, k: int, fallback: list[str] | None = None) -> tuple[list[str], int]:
    """Lines of generated text -> up to k questions. Returns (questions, number parsed before padding).

    Numbering and bullets are stripped; lines shorter than 3 words are dropped; duplicates removed.
    If fewer than k are found, the list is padded from ``fallback`` (generic set) so the run continues;
    the count of real generated questions is returned so the padding can be reported.
    """
    out, seen = [], set()
    for line in text.splitlines():
        q = _PREFIX.sub("", line).strip().strip('"').strip()
        if len(q.split()) < 3:
            continue
        if not q.endswith("?"):
            if "?" in q:
                q = q[: q.index("?") + 1]
            else:
                continue
        key = q.lower()
        if key not in seen:
            seen.add(key)
            out.append(q)
        if len(out) >= k:
            break
    n_parsed = len(out)
    for q in (fallback or PROBE_SETS["generic"]):
        if len(out) >= k:
            break
        if q.lower() not in seen:
            out.append(q)
    return out[:k], n_parsed
