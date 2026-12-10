# Can a memory bank learn which records improve prediction?

**Future attention was learnable in this experiment. The next-token value of keeping a record exact was much harder to predict.** The attention-trained head reached **75.3%** balanced accuracy on attention preference. The same head reached **50.7%** on token-loss preference, and training directly on token loss reached **51.7%**. The utility-trained head did not pass the matched advance gate. [Previous archive-free admission experiment](KV_CAUSAL_ADMISSION.md)

![Fit and calibration curves for the three objectives, and held preference accuracy on both labels](../demo/kv-retention-learning.png)

## A one-record counterfactual

Start with the frozen SmolLM2 causal retention policy. At the final older append, swap one exact record for one candidate that would otherwise be compressed. Recompute the residual centroids so each record still appears once. The swap uses the same 48 exact slots, the same 15 residual slots and the same reserve in either arm. Only one later layer receives the changed bank. Rerun the next 256 queries through the remaining layers and measure ordinary token loss on the final 128 targets. That paired loss difference is the utility label. The attention label measures native attention to the same two candidates at the same incoming scored queries.

The nine scoring features come from the bounded state and arriving prefix. The two objectives and scrambled utility control share an 88-parameter scorer, three paired initializations, and 200 updates. Checkpoints are chosen on separate calibration hosts. Fit, calibration and audit use **640, 280 and 360 pairs**, from **306, 134 and 171** disjoint web hosts. These are admission experiments inside the archived web tape. The publisher-shift corpus stays separate.

| Rule or learning target | Balanced accuracy on future attention | Balanced accuracy on token-loss preference |
| --- | ---: | ---: |
| Future attention | 75.3% | 50.7% |
| Token-loss utility | 47.3% | 51.7% |
| Scrambled utility | 52.1% | 51.2% |
| Persistent credit | 50.0% | 50.0% |

The bars at right show the range across three seeds. They are separate from paired host-bootstrap intervals. The utility-trained head changes ordinary loss by **+0.000017 [−0.000307, +0.000387] nats/token** in gain units versus the attention-trained head, **−0.000017 [−0.000448, +0.000452]** versus persistent credit, and **−0.000023 [−0.000178, +0.000110]** versus the scrambled control. The average perfect pair chooser would gain **0.00134 nats/token** over choosing either record at random. It sees the outcome and is a local ceiling. Calibration selects update **0, 0, 10** for the utility head and **50, 50, 25** for the attention head. The utility fit lowers training loss while calibration loss rises.

## Which record helps depends on the next targets

![The attention preference usually points in the same direction across two halves of the suffix. Token-loss preference often changes direction.](../demo/kv-retention-horizon.png)

On the same 360 audit pairs, attention preference has the same sign in the first and last 64 scored targets **81.4% [77.4%, 85.2%]** of the time. The paired token-loss preference agrees **48.3% [42.8%, 53.8%]** of the time. Their between-half correlations are **0.693 [0.520, 0.834]** for attention and **−0.018 [−0.124, 0.073]** for utility. Both intervals are paired by host. This diagnostic changes the set of targets used to score the same deterministic intervention. For these pairs, a record that helps predict one part of the suffix frequently hurts on the other part. The plots use symmetric logarithmic axes to retain signs and show the full range.

The original projection rounds logits to BF16 before converting them for scoring. A separate replay applies the output projection in FP32 to the exact same hidden states and stored weights. The two precisions agree on the full-suffix utility preference for **68.3% [63.3%, 73.3%]** of pairs. FP32 reduces the mean absolute full-suffix effect from **0.00267** to **0.00147 nats/token**, yet the two halves still favor the same record only **48.6% [42.9%, 54.2%]** of the time. Final-output rounding therefore changes a substantial share of labels, and controlling it leaves the within-suffix instability. The heads and original decision stay frozen in this sensitivity check. [Precision audit](kv-retention-precision-audit.json)

Lean verifies the exact loss gain of a paired selection relative to a fair choice, the perfect chooser ceiling, and cancellation of equal and opposite preferences across target blocks. HiPerGator array **55154846** produced the three label roles. Replay **55154997** reproduces the original audit pairs and labels. Replay **55155461** completes the FP32 sensitivity check, and local CPU fitting reproduces the model and report bytes. These results scope the learning failure to this candidate set, objective, representation and exposure. They leave closed-loop learned admission and independent-publisher generalization open. [Learning audit](kv-retention-learning-audit.json) · [Horizon audit](kv-retention-horizon-audit.json) · [Lean proof](SwapUtility.lean) · [Axiom audit](SwapUtility.audit)
