# A late marker helps, but predicting it did not recover the benefit

**Giving the decoder the true marker after its first block reduced perplexity by 0.79–1.14% on previously scored XSum and arXiv articles.** The marker is computed from the prefix when the input rule combines neighboring token embeddings. No answer label is supplied. A model trained to recognize this same event reached 98.7–99.8% accuracy but did not reliably improve next-token prediction.

![Adding a learned vector gated by different signals](effects.png)

## What changed?

The decoder computes its ordinary first block state h. We add a vector v scaled by a scalar gate g, giving h + gv before the second block. All late vectors have 192 trainable entries and start at zero. The online reader uses binary cross entropy on the pre-addition state. Next-token gradients never flow through the predicted probability. Supervision in Q adds a separate gradient at that state, scaled to 10% of the language gradient norm. The prediction network still trains on the ordinary next token in every condition.

- **L** uses the actual bit at both training and inference. **C** always emits one. **S** uses a shuffled whole-window mask, a control only.
- **P** uses the marker probability from the detached reader. **E** instead predicts a frequency-matched token grouping. **Q** adds marker supervision to P.
- **B** retains the original model with a diagnostic reader. **F** supplies the marker at the input. **T** applies the auxiliary loss without the new vector.

## Primary comparisons

Nine paired starts per architecture. Each fit had 9,830,400 next-token training exposures. Each source supplied 2,048 previously opened articles with 150 targets per article. Savings are baseline minus candidate NLL in millinats per target, so positive is favorable. Intervals use 60,000 paired draws over starts and 64 contiguous article blocks, adjusted over all 44 tests. Each pass also required at least eight favorable starts.

| Decoder and source | L vs B | P vs B | Q vs B |
|---|---:|---:|---:|
| Dot XSum | +7.90 [5.20, 10.35] | −0.09 [−1.63, 1.72] | −1.64 [−10.43, 9.87] |
| Dot arXiv | +11.42 [5.07, 19.24] | −0.41 [−1.81, 0.59] | +0.94 [−13.87, 15.74] |
| Radial XSum | +8.73 [6.26, 11.22] | +0.39 [−0.79, 1.83] | +0.22 [−6.90, 8.07] |
| Radial arXiv | +9.72 [2.58, 16.13] | +0.17 [−1.24, 1.26] | +3.52 [−12.06, 18.49] |

L cleared all twelve comparisons with B, C and S. Top-one gains were 0.007–0.021 percentage points. P passed zero of sixteen against B, C, S and E. Q passed zero of sixteen against P, T, B and E. The intervals for Q still permit modest gains and losses. This was not a registered head-to-head test of L against Q. Both architectures benefited from late access.

## Why didn't the learned gate work?

The late vector learned under the true bit had mean norm 1.78–1.79. Under P it was 0.20, and under Q it was 0.37. Vector length is descriptive. Holding all learned weights fixed gives another check.

| Inference edit | Change in loss, millinats per target |
|---|---:|
| Disable the true-bit vector in L | +22.10 to +38.22 |
| Disable the predicted vector in P | −0.61 to −0.17 |
| Disable the supervised predicted vector in Q | +0.31 to +0.77 |
| Give P the true bit | −0.47 to −0.29 |
| Give Q the true bit | −0.09 to −0.04 |

These are ranges of cell means, descriptive across the two models and sources. Last-minute correction of the predicted bit had little effect in the fitted Q models. Learned reliance on the added vector was much weaker. Terminal prediction errors alone are an incomplete explanation. Removing a feature after training is a distribution shift, so its cost can exceed the benefit of training with it.

## Evidence

[Decision rules](PLAN.md) · [All 44 tests](tests.csv) · [NLL, perplexity, accuracy and reader scores](scores.csv) · [Fixed-weight interventions](diagnostics.csv) · [Matched erasure on the earlier models](spectral/README.md).

The six jobs produced 126 new fits, including 18 exact baseline replays. An independent implementation checked the earlier controls, 72 score rows, 48 zero-vector interventions, 16 replacements and every registered comparison. This is a shared mechanism result on small decoders. It does not establish fresh-source transfer, a broad pretraining improvement or a radial-attention advantage.

## When does the decoder learn to rely on the marker?

[Switch the input after 256 updates](handoff/README.md) to separate early access from late prediction. The scripts in these folders document the computation. They expect private training arrays, archived fit receipts and the original study directories. The handoff uses the same decoder and training helpers as this folder. The CSV tables and independent audit summaries can be read without those inputs.
