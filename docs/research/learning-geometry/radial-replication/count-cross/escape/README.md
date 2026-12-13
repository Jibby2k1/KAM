# How much should a model trust an exact phrase?

A two-token count predictor remembers what followed a particular pair. With sparse observations, it can assign too little probability to perfectly reasonable new endings. We measured the cost of that confidence with the decoder removed.

![Contribution by depth and whether the continuation was observed](backoff.png)

| Source | Targets | Original perplexity | Smooth one only | Smooth two only | Smooth both | Two-token share of saving |
|---|---:|---:|---:|---:|---:|---:|
| Reuters | 153,600 | 158.75 | 152.95 | 139.89 | 134.90 | 77.4% |
| Reviews | 153,600 | 155.10 | 150.49 | 137.85 | 133.91 | 79.8% |
| XSum | 230,400 | 122.29 | 118.84 | 112.83 | 109.81 | 74.1% |
| arXiv | 230,400 | 149.36 | 142.40 | 134.82 | 128.70 | 68.4% |
| C4 | 230,400 | 218.20 | 209.82 | 193.50 | 186.27 | 75.6% |

Lower perplexity is better. The last column divides the two-token saving by the total saving in mean log loss. We averaged each change over the two possible orders because the shorter prediction feeds into the longer one. Both contributions were positive on each panel, and all five adjusted intervals for one minus two lay below zero. Each model uses the same training windows and byte tokenizer.

## Why the same update helps and hurts

Imagine that a pair occurred 12 times with three distinct endings. An ending never seen after that pair has a 10% probability under the shorter context. The original table gives the ending 3 × 0.10 / 15 = 2%. Doubling the smoothing weight raises that to 6 × 0.10 / 18 = 3.33%. An ending seen six times, also given 10% by the shorter context, falls from 42% to 36.67%.

For a context seen n times with t distinct continuations, let k count the observed ending and p be the shorter prediction. At fixed p the difference is

    (k + 2tp)/(n + 2t) − (k + tp)/(n + t)
    = t(np − k) / ((n + t)(n + 2t)).

The change helps when the shorter prediction exceeds the observed relative frequency. Even a familiar ending can benefit. For an unseen ending after a known phrase, the probability multiplier is 2(n+t)/(n+2t). It depends only on the context counts. A wholly absent context already backs off and has no direct two-token effect.

On Reuters, 64,636 new endings after known pairs contributed +0.17187 nats per target across the panel. The 75,708 familiar endings contributed −0.04584. The remaining 13,256 targets used shorter contexts. Net saving at this level was +0.12603 nats per target. The opposite signs occurred on every panel. Whether the realized ending was familiar is known only after seeing the answer.

## Evidence boundaries

These are deterministic counts on previously scored documents. The 20 adjusted intervals use 100,000 paired bootstrap draws over blocks of 32 articles with a Bonferroni family level of 95%. Block resampling cannot rule out related stories. An independent sorted lookup checked both endpoints on all 998,400 targets. The ten source means also matched earlier stored results to within one millionth of a nat. Replay requires private arrays and prior receipts. This study does not measure neural mixing, long-range retrieval or transfer to an untouched corpus.

[Scores](scores.csv) · [Adjusted intervals](tests.csv) · [Contributions](parts.csv) · [Study design](PLAN.md) · [Verification](audit.log)

[Lean proof](Escape.lean) and [audit](escape.log) verify the exact difference, improvement condition and multiplier bound. Holding the shorter prediction fixed, the saving for a previously unseen continuation is less than one bit. The per-level bound does not apply directly to simultaneously changing both levels.
