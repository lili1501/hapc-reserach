"""RULER-style synthetic workload with known answers and controlled topic drift.

A long filler text hides many key-value facts ("The special code for <key> is
<value>."). Facts are grouped into topics that sit in different parts of the
document. Questions ask for one key's value; which topic is asked about follows
a popularity distribution that can change at a known point (drift).
"""

from __future__ import annotations

import random

import numpy as np

from .data import Document, Question

FILLER = [
    "The grass is green.",
    "The sky is blue.",
    "The sun is yellow.",
    "Here we go.",
    "There and back again.",
]

_WORDS = (
    "amber birch cedar delta ember falcon garnet harbor iris jasper kestrel lotus maple nectar "
    "onyx pepper quartz raven sable tulip umber violet willow xenon yarrow zephyr acorn basil "
    "cobalt dune elm fern glacier hazel indigo juniper kelp lilac meadow nutmeg olive pine "
    "quill reed sage thistle urchin vale wren yew zinnia"
).split()


def make_synthetic_document(
    n_topics: int = 8,
    facts_per_topic: int = 10,
    filler_sentences: int = 3000,
    n_questions: int = 300,
    zipf_s: float = 1.2,
    drift_at: float | None = 0.5,
    seed: int = 0,
) -> Document:
    """Build one synthetic document and its question stream (in arrival order).

    filler_sentences=3000 gives roughly 13K words (very roughly 17K tokens).
    drift_at: fraction of the stream after which topic popularity is reshuffled
    (None = no drift).
    """
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)

    # facts: unique keys, 6-digit values, each fact belongs to one topic
    words = list(_WORDS)
    keys = set()
    while len(keys) < n_topics * facts_per_topic:
        keys.add(f"{rng.choice(words)}-{rng.choice(words)}-{rng.randint(10, 99)}")
    keys = sorted(keys)
    rng.shuffle(keys)
    facts = [(key, str(rng.randint(100000, 999999)), i // facts_per_topic) for i, key in enumerate(keys)]

    # topic t lives in the t-th slice of the document
    sentences = [rng.choice(FILLER) for _ in range(filler_sentences)]
    slice_len = filler_sentences // n_topics
    inserts = {}
    for key, value, topic in facts:
        pos = rng.randrange(topic * slice_len, (topic + 1) * slice_len)
        inserts.setdefault(pos, []).append(f"The special code for {key} is {value}.")
    out = []
    for i, s in enumerate(sentences):
        out.extend(inserts.get(i, []))
        out.append(s)
    text = " ".join(out)

    # question stream with Zipf topic popularity, reshuffled at the drift point
    def popularity():
        ranks = nprng.permutation(n_topics) + 1
        p = 1.0 / ranks**zipf_s
        return p / p.sum()

    p_before = popularity()
    p_after = popularity() if drift_at is not None else p_before
    by_topic = {t: [f for f in facts if f[2] == t] for t in range(n_topics)}
    questions = []
    for i in range(n_questions):
        p = p_before if drift_at is None or i < drift_at * n_questions else p_after
        topic = int(nprng.choice(n_topics, p=p))
        key, value, _ = by_topic[topic][int(nprng.integers(len(by_topic[topic])))]
        fact = f"The special code for {key} is {value}."
        start = text.find(fact)
        questions.append(
            Question(qid=f"syn{seed}-{i}", text=f"What is the special code for {key}?", answers=[value], region=topic,
                     evidence=[(start, start + len(fact))])
        )
    return Document(f"synthetic-{seed}", f"Synthetic document {seed}", text, questions, "synthetic", n_regions=n_topics)
