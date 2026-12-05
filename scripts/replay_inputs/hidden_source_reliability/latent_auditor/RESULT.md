# Can the reader learn to trust the auditor?

The signed-product reader previously learned to use verified audits when source reliability was hidden or disputed. Here the reliability of the auditor is hidden too. Repeated independent reviews make auditor quality identifiable, but the matched trained readers learn almost none of that extra signal. A separately fitted counter recovers it, and training the signed reader with that counter fails the registered factual-improvement criterion. [Earlier hidden-source comparison](../RESULT.md) · [Learning figure](../../../../docs/demo/media/latent-auditor-learning.png)

## What the readers see

Two sources report a binary fact that sometimes switches. An audit independently checks whether a source is right. The auditor has one error rate per history, either 10% or 25%. Its type and the sources’ true reliabilities are hidden. A public badge gives a prior on source reliability. At an audit time, each model sees two checks. In the first lane the checks refer to the same correctness event, with independent errors. In the second they refer to two separate correctness events for the same source. There are two observations in both lanes, with identical latent fact histories. The copied-error panel introduces a 52% chance that the second check repeats the first auditor’s error on the same event. It is a separately drawn stress panel.

The direct GRU, signed gate with an audit tally, and signed gate with an explicit quality slot have **581 trainable parameters** each, paired initialization, and the same observable inputs. Each receives **1,228,800 factual targets** and the same number of independently sampled agreement targets. The agreement label is observable in the generator for an extra duplicate check. Only that auxiliary loss trains the agreement head. There are five paired fits and six saved checkpoints. Main evaluation uses 2,592 held length-32 histories in each lane with hazard–audit combinations omitted from fitting. The prefix-only oracle knows the data-generating rates and updates jointly over the hidden fact and source and auditor types. It receives the same visible history as the readers. The oracle also knows the copied-error law when tested there.

For independent checks of one event with error probability `e`, agreement has probability `(1−e)² + e²`. It is 82% for the more accurate auditor and 62.5% for the other, regardless of whether the source was actually correct. When mistakes are copied, 25% error with a 52% chance of copying also gives 82% agreement. This is why a count can be a strong reliability signal under independence and a misleading one under another observation law.

## What changes with training

The table shows terminal Brier score for the higher-error auditor type. Lower is better. A constant probability of one-half scores 0.25. The learned head’s score uses the known two-type agreement rates to interpret its predicted agreement probability, as an evaluation transform. The counter uses its own fitted mixture posterior.

| Reviews | Exact oracle | Matched GRU | Signed with tally | Signed with learned quality slot | Fitted counter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same event | 0.16212 | 0.24840 | 0.24592 | 0.24602 | 0.16617 |
| Separate events | 0.21707 | 0.24643 | 0.24424 | 0.24445 | 0.25000 |
| Same event, copied errors | 0.20349 | 0.24720 | 0.24581 | 0.24619 | 0.27572 |

Same-event duplicate checks improve oracle calibration substantially relative to the separate-event lane. The learned explicit-channel arm does not recover the improvement. On a balanced pair edit at an otherwise unchanged contrary report, same-event agreement moves the oracle’s next-agreement forecast by **3.633 percentage points**. The explicit head moves **0.087 points**. The exact immediate factual forecast shifts by **−0.900 points** in the signed intervention coordinates, and the learned factual forecast moves **−0.200**. Replacing just the readout’s selected quality input moves the learned factual prediction by **+0.011 points**, with the interval spanning zero. The wrong-source sham is exactly zero. Other encoder pathways remain intact.

On held same-event histories, excess factual log loss over the exact filter is **0.014974** nats for the GRU, **0.011545** for the signed tally, and **0.011676** for the signed explicit quality head. The explicit arm beats the GRU by **0.003298 [0.000947, 0.005648]**. The registered signed-tally-minus-explicit contrast is **−0.000131 [−0.000356, +0.000094]**, missing the gain of 0.001 nats. Intervals are paired over five training seeds. Separate fixed-seed held-history intervals are in the receipts.

## Can the factual reader use a better estimate?

The counter fits two Bernoulli agreement rates by EM on the original training tapes. Its two latent types have equal prior weight. It uses observed agreements alone. For the independent same-event lane, it correctly classifies **75.08%** of held auditors, close to **75.42%** for the oracle. Its Brier score rises above 0.25 when errors are copied. The correctly specified oracle still improves over that reference.

| Same-event test | Factual gain, nats per prediction | Five-seed 95% interval |
| --- | ---: | ---: |
| Insert counter into frozen reader | −0.000165 | [−0.000309, −0.000022] |
| Train with counter versus signed tally | +0.000017 | [−0.000186, +0.000219] |
| Counter-trained model versus its frozen counter erasure | +0.000086 | [+0.000055, +0.000117] |

The first row holds the encoder and all weights fixed and swaps the counter into the scalar readout slot of the fitted explicit-channel reader. The next two use a fresh held panel of 3,072 length-40 histories per lane, with a separately seeded copied-error panel. The counter-trained comparison conditions on the estimate from its first update. Its training tapes, target exposure and initialization match the signed baseline. In the erasure, setting the frozen counter input to its episode prior leaves the remaining encoder inputs unchanged.

## What a perfect auditor estimate is worth here

Under log loss, the expected value of revealing the auditor type equals the drop in predictive entropy for the next fact, equivalently the posterior average of the conditional KL divergences. On the fresh same-event panel, an exact reader that additionally learns the true auditor type gains **0.000068 [0.000062, 0.000073] nats per factual prediction**. The corresponding gains are **0.000365** with separate-event reads and **0.000159** with copied errors. The intervals here resample held histories for the exact rule. The small gain measures the information value of adding the type to this generator’s visible history. A reader can still have substantially larger approximation error or benefit from other representational changes.

Lean verifies the finite two-outcome entropy/KL identity. Strictly positive probabilities give it the log-loss interpretation here. The audit proofs also verify a single-check ambiguity, the same-event agreement identity and its strict monotonicity below chance, and a legal correlated-error pair with the same agreement rate. These results apply under their stated observation laws. [Auditor proof](HiddenAuditor.lean) · [Forecast proof](ForecastInformation.lean) · [Exact computations](scope.safe.json)

## Where the evidence applies

The earlier held source-trust intervention found a useful signed weight when audits reliably indicated source correctness. Corrupting audit signs reversed the model ranking. With the audit error rate supplied, exact zero-weight behavior at chance reliability could be enforced; average held loss barely changed against the raw signed gate. The present study adds the case where audit quality itself must be inferred, and separates the identifiability of the evidence, its recovery by learning, and its value to the fact forecast. [Measurement shift](../verification_shift/RESULT.md) · [Known audit quality](../quality/RESULT.md)

The native Fed revision archive checks temporal cutoffs and published values, and does not identify an auditor’s hidden reliability. The ordinary WikiText experiment gives a separate native control for the distinction between representing a cue and using it. Joint training with a literal older-word cache improves early likelihood, and its final contrast with the fixed cache spans zero. The trust result is a mechanism claim about generated revisions with independently sampled histories, with native unknown-auditor transfer unmeasured. [Fed revision archive](../../fed_g17_revision_source/README.md) · [WikiText likelihood and cache interventions](../../wiki_auxiliary_cue_learning/joint_fit/RESULT.md)

## Reproduction

HPG L4 fixture **54319824**, matched fit **54319825**, held **54319826**, counter fit **54320069**, and fresh held **54320070** all exited successfully. The frozen substitution was replayed locally against the exact HPG checkpoint hashes. Independent CPU fits reproduce the held source hashes and decisions. Final individual-seed factual regret agrees within **0.000004** nats in the main study and **0.000004** in the counter-trained study, across all tested lanes and arms. This stage reserved zero Bala GPUs. [Main CPU replay](cpu-summary.safe.json) · [Counter-trained CPU replay](cpu-conditioned-summary.safe.json) · [Auditor Lean audit](lean-verification.txt) · [Forecast Lean audit](forecast-lean-verification.txt)

The protocols and exact source digests were frozen before each corresponding held evaluation. Trainable parameter counts and target exposures are matched. The readers and fixed counter have different operations. Workload comparisons are outside this study. [Main fit protocol](FIT_PROTOCOL.md) · [Frozen counter protocol](COUNTER_PROTOCOL.md) · [Counter-training protocol](CONDITIONED_PROTOCOL.md)

From this directory, with Python, NumPy, PyTorch, and Matplotlib available, replay the published analysis:

```sh
python -B report.py rows.safe.json.gz /tmp/latent-main.json
python -B counter_report.py frozen counter.safe.json /tmp/latent-counter.json
python -B counter_report.py conditioned conditioned-rows.safe.json.gz /tmp/latent-trained.json
python -B plot.py /tmp/latent-main.json /tmp/latent-counter.json /tmp/latent-trained.json /tmp/latent-auditor.png
PYTHONPATH=.. python -B scope.py /tmp/latent-scope.json
```

The initial and counter-trained workers include the commands to run the fit and held stages. The binary weights remain separate. [Initial worker](worker.sbatch) · [Counter-trained worker](conditioned.sbatch) · [Initial aggregate archive](rows.safe.json.gz) · [Counter-trained aggregate archive](conditioned-rows.safe.json.gz)
