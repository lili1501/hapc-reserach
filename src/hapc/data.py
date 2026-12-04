"""Dataset download, loading, and question-stream construction.

Two public datasets are turned into "shared prefix + many questions" workloads:

* SQuAD v1.1: all paragraphs of one Wikipedia article are joined into one long
  document; every question remembers which paragraph it came from (its region).
* QuALITY v1.0.1: long articles with multiple-choice questions. Records that
  share an article_id are merged so each article has one question list.

Both are downloaded from the authors' GitHub repositories, which also works on
clusters where the Hugging Face hub is slow or blocked.
"""

from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

SQUAD_URLS = {
    "train": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/train-v1.1.json",
    "dev": "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json",
}
QUALITY_URLS = {
    split: f"https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.{split}"
    for split in ("train", "dev", "test")
}


@dataclass
class Question:
    qid: str
    text: str
    answers: list[str] = field(default_factory=list)  # SQuAD / synthetic: acceptable answer strings
    options: Optional[list[str]] = None  # QuALITY: four answer options
    gold: Optional[int] = None  # QuALITY: 0-based index of the correct option
    region: Optional[int] = None  # paragraph (SQuAD) or topic (synthetic) the question is about
    evidence: list[tuple[int, int]] = field(default_factory=list)  # char spans in Document.text holding the answer
    prefix: Optional[str] = None  # RULER: answer prefix the model completes (question text is then used as-is)
    max_new_tokens: Optional[int] = None  # RULER: generation length for this question
    match_all: bool = False  # RULER: correct only if EVERY gold answer appears in the prediction


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    questions: list[Question]
    source: str
    n_regions: int = 1

    @property
    def n_words(self) -> int:
        return len(self.text.split())


# --------------------------------------------------------------------------- download


def download(url: str, dest: Path, overwrite: bool = False) -> Path:
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    return dest


def download_all(data_dir: str | Path = "data/raw", quality_splits=("train", "dev")) -> dict[str, Path]:
    """Download SQuAD v1.1 (train, dev) and QuALITY v1.0.1 (labeled splits by default)."""
    data_dir = Path(data_dir)
    paths = {}
    for split, url in SQUAD_URLS.items():
        paths[f"squad_{split}"] = download(url, data_dir / "squad" / f"{split}-v1.1.json")
    for split in quality_splits:
        url = QUALITY_URLS[split]
        paths[f"quality_{split}"] = download(url, data_dir / "quality" / f"QuALITY.v1.0.1.htmlstripped.{split}")
    return paths


# --------------------------------------------------------------------------- loaders


def _sentence_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Character span of the sentence(s) in `text` covering [start, end)."""
    left = max(text.rfind(p, 0, start) for p in (". ", "? ", "! ", "\n"))
    left = 0 if left < 0 else left + 2 if text[left] != "\n" else left + 1
    rights = [i for i in (text.find(p, end) for p in (". ", "? ", "! ", "\n")) if i >= 0]
    right = min(rights) + 1 if rights else len(text)
    return left, right


def load_squad(path: str | Path, min_words: int = 0, max_words: int = 10**9) -> list[Document]:
    """One Document per Wikipedia article; paragraphs joined with blank lines.

    Each question keeps its paragraph index (region) and the character span of
    the sentence(s) holding each gold answer (evidence), in the joined text.
    """
    data = json.loads(Path(path).read_text())["data"]
    docs = []
    for a_idx, article in enumerate(data):
        paras = article["paragraphs"]
        text = "\n\n".join(p["context"] for p in paras)
        n_words = len(text.split())
        if not (min_words <= n_words <= max_words):
            continue
        questions, offset = [], 0
        for p_idx, p in enumerate(paras):
            ctx = p["context"]
            for qa in p["qas"]:
                spans = set()
                for a in qa["answers"]:
                    s0 = a["answer_start"]
                    l, r = _sentence_span(ctx, s0, s0 + len(a["text"]))
                    spans.add((offset + l, offset + r))
                questions.append(Question(qid=qa["id"], text=qa["question"], answers=[a["text"] for a in qa["answers"]],
                                          region=p_idx, evidence=sorted(spans)))
            offset += len(ctx) + 2
        title = article["title"].replace("_", " ")
        docs.append(Document(f"squad-{a_idx}", title, text, questions, "squad", n_regions=len(paras)))
    return docs


def load_quality(path: str | Path, require_labels: bool = True) -> list[Document]:
    """One Document per article; question sets from different writers are merged.

    The test split has no gold labels, so with require_labels=True its
    questions are dropped (and articles left with no questions are skipped).
    """
    merged: dict[str, Document] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            doc = merged.setdefault(
                r["article_id"],
                Document(f"quality-{r['article_id']}", r["title"], r["article"], [], "quality"),
            )
            for q in r["questions"]:
                if require_labels and "gold_label" not in q:
                    continue
                gold = q["gold_label"] - 1 if "gold_label" in q else None  # file is 1-based
                doc.questions.append(
                    Question(qid=q["question_unique_id"], text=q["question"], options=q["options"], gold=gold)
                )
    return [d for d in merged.values() if d.questions]


# --------------------------------------------------------------------------- streams


def make_stream(
    doc: Document,
    mode: str = "shuffled",
    n: Optional[int] = None,
    seed: int = 0,
    zipf_s: float = 1.0,
) -> list[Question]:
    """Order a document's questions into the stream that "users" send.

    ordered  : original dataset order. For SQuAD this walks through the article
               paragraph by paragraph, so the topic drifts over time.
    shuffled : uniformly random order (no drift, no topic preference).
    skewed   : some regions are popular. A random Zipf(s) popularity is given to
               regions; n questions are drawn without replacement with weight
               proportional to their region's popularity, then shuffled, so
               early and late questions follow the same popularity.
    """
    rng = random.Random(seed)
    qs = list(doc.questions)
    n = len(qs) if n is None else min(n, len(qs))
    if mode == "ordered":
        return qs[:n]
    if mode == "shuffled":
        rng.shuffle(qs)
        return qs[:n]
    if mode == "skewed":
        regions = sorted({q.region for q in qs})
        ranks = list(range(1, len(regions) + 1))
        rng.shuffle(ranks)
        pop = {r: 1.0 / (k**zipf_s) for r, k in zip(regions, ranks)}
        w = np.array([pop[q.region] for q in qs], dtype=float)
        nprng = np.random.default_rng(seed)
        idx = nprng.choice(len(qs), size=n, replace=False, p=w / w.sum())
        picked = [qs[i] for i in idx]
        rng.shuffle(picked)
        return picked
    raise ValueError(f"unknown stream mode: {mode}")


def split_history_future(stream: list[Question], n_future: int) -> tuple[list[Question], list[Question]]:
    """History = everything before the last n_future questions; future = the last n_future.

    History questions are used only to build scores; future questions are used
    only for evaluation, so no question is evaluated on a cache built from its
    own attention.
    """
    if n_future >= len(stream):
        raise ValueError("stream too short for the requested number of future questions")
    return stream[:-n_future], stream[-n_future:]
