# Response to proposal feedback

| Feedback | What the revised plan does | Where |
|---|---|---|
| **Must:** closed-book memorization check | Week 1: each sampled question is asked with no document and with the full document. Results are reported on the *context-dependent* subset (wrong closed-book, right open-book). If that subset is under 50% of SQuAD questions, QuALITY and the synthetic set become the primary evaluation. | `scripts/closed_book.py`, report Sec. a-b |
| **Must:** stronger history baseline | SnapKV-last-N: mean attention of the last N questions with the same top-k as HAPC. Ablations: HAPC without decay, HAPC without prior. | `src/hapc/scoring.py` (`mode="window"`), `runner.py` |
| Novelty vs KVzip / Expected Attention / recent reuse | (1) head-to-head at equal budget with paired bootstrap intervals, (2) ablations that isolate history, decay and blending, (3) share of the gap to an attention oracle that HAPC closes. Predictions are stated in advance (largest gain on skewed streams, smallest on shuffled SQuAD). | report Sec. e |
| Oracle upper bound | Attention oracle: each future question compresses with its own attention. | `runner.py` (`attention_oracle`) |
| Shuffled vs ordered | Three streams: ordered (natural drift), shuffled, skewed (popular sections). | `src/hapc/data.py` (`make_stream`) |
| Drift detector cost, 5-week scope | CPU tier and drift detector are stretch goals; detector cost is timed if built. | report Sec. c, f |
| Week-one check | Closed-book test + Expected Attention end to end in KVPress. | `scripts/slurm/week1.sbatch` |

**Revised contribution (hypothesis):** For documents that many users query, ranking KV entries by a decayed,
prior-blended record of past questions' attention keeps the tokens new questions need better than
query-agnostic compression (KVzip, Expected Attention) and better than reusing the last N questions'
attention, at 10-20% budgets, once a modest number N of questions has been seen, and most clearly when
interest concentrates on parts of the document.
