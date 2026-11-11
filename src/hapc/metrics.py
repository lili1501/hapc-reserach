"""Answer-quality metrics."""

from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """SQuAD normalization: lowercase, drop punctuation and articles, squeeze spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: list[str]) -> float:
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(g) for g in golds))


def f1(prediction: str, golds: list[str]) -> float:
    def one(pred, gold):
        pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if not pt or not gt:
            return float(pt == gt)
        if same == 0:
            return 0.0
        prec, rec = same / len(pt), same / len(gt)
        return 2 * prec * rec / (prec + rec)

    return max(one(prediction, g) for g in golds)


def contains_answer(prediction: str, golds: list[str]) -> float:
    """Lenient check for chatty models: a gold answer appears inside the prediction."""
    p = normalize_answer(prediction)
    return float(any(normalize_answer(g) and normalize_answer(g) in p for g in golds))


def parse_choice(prediction: str, n_options: int = 4) -> int | None:
    """First option number (1..n) in the text, returned 0-based; None if absent."""
    m = re.search(rf"\b([1-{n_options}])\b", prediction)
    return int(m.group(1)) - 1 if m else None
