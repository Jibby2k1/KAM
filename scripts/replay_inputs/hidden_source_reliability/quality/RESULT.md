# Known audit quality makes exact suppression possible

The frozen signed gate previously failed when audit signs were randomized. Giving all three new readers the audit error rate, and training on a mixture of audit qualities, restores the signed readers' advantage over the matched GRU even at chance audit quality. The explicit scaling rule makes the predictions exactly invariant to those audits. It misses the registered prediction-improvement threshold against the raw, quality-aware signed reader. The average raw-minus-scaled difference at the held interpolation levels is **−0.00015 [−0.00026, −0.00003] nats per prediction**. [Registered protocol](PROTOCOL.md) · [Learning and erasure figure](../../../../docs/demo/media/known-audit-quality.png)

| Observed audit sign error probability | Scaled signed regret | Raw signed regret | GRU regret |
| --- | ---: | ---: | ---: |
| 0.00 | 0.01582 | 0.01595 | 0.02159 |
| 0.15 | 0.01319 | 0.01304 | 0.01791 |
| 0.30 | 0.01189 | 0.01174 | 0.01597 |
| 0.50 | 0.01122 | 0.01144 | 0.01501 |

Regret is excess expected log loss over the exact joint filter with the same error-rate metadata. The held panel has **2,304 fresh histories** of 28 reports and uses three hazard–audit combinations omitted during training. All readers have **498** trainable parameters, matched initialization, the same evidence by forecast time and **1,228,800** next-state training labels per fit. The training conditions include noisy audits and expose their quality together. The test measures the combined effect of those two changes relative to the earlier frozen study. [Per-seed losses and intervals](summary.safe.json)

At an error rate of 0.50, suppressing the already uninformative audits changes the raw signed forecasts by an average absolute **0.721 percentage points** and the GRU forecasts by **0.701 points**. The scaled input encodes the invariance, so its forecast changes by exactly zero. Its predictive gain over raw signed at that level is **0.00021 [0.00004, 0.00038]**. Average forecast loss and exact input invariance answer separate questions.

If the uncorrupted source match probability is $r$ and an audit sign flips with probability $e$, its observed match probability is $e+(1-2e)r$. Lean verifies that the difference between sources shrinks by $1-2e$ and vanishes at chance error. Scaling the neural features encodes this endpoint exactly. It remains an inductive bias at intermediate error levels, where the exact Bayesian likelihood works on probabilities and log odds. [Lean statements](AuditAttenuation.lean) · [Axiom audit](lean-verification.txt)

## Reproduction

HiPerGator fixture **54318842**, fit array **54318843**, and held array **54318844** completed on UF DSI L4 with exit 0:0. No Bala GPUs were used. The independently trained CPU replay reproduces all final paired gaps to within **0.000003 nats** and matches the held panel hash. The source package uses the same reader and generated data family as the parent study. From this folder set `PYTHONPATH=..:../verification_shift` to run `quality.py` using the standard fixture, fit, and held stages and an empty checkpoint directory. Run `python -B report.py rows.safe.json.gz summary.safe.json` and `python -B plot.py summary.safe.json known-audit-quality.png` to replay the public outputs. [Fit and held archive](rows.safe.json.gz) · [CPU replay](cpu-summary.safe.json)

The follow-up hides the audit error rate and compares inferred quality under independent and copied reviews. [Hidden auditor results](../latent_auditor/RESULT.md)
