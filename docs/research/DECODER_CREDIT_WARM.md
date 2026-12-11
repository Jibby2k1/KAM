# Does decoder credit still help after the cold run?

Targeted credit still helps after 8,192 updates. When we switch on the floor at that point, held next-token prediction improves from either starting checkpoint. Most of the final difference between the two histories was already present before the switch.

![Four learning curves on a fixed development panel. Earlier floor training produces a large difference between the starts. Continuing the floor improves both histories by a smaller amount.](../demo/decoder-credit-warm.png)

## Same checkpoint, different next updates

We continued ordinary and targeted-floor checkpoints for another 4,096 AdamW updates. Per seed and history, the two current objectives start from the same decoder weights and exact optimizer moments. The floor adds decoder credit only when the ordinary likelihood gives the decoder less than half of the credit for a target. Each continuation sees the same 8,388,352 bytes at a fixed learning rate of 0.00003. The replay experiment resumes the original sample stream on the archived training tape. On a separate set of 170,333 development targets from 256 hosts, the floor improves active and decoder-only loss in every seed from both starting histories.

| Starting history | Current objective | Memory enabled perplexity | Decoder-only perplexity |
|---|---|---:|---:|
| Ordinary | Ordinary | 30.5880 | 41.6909 |
| Ordinary | Floor | 30.4461 | 41.0315 |
| Floor | Ordinary | 28.2410 | 37.6318 |
| Floor | Floor | 28.1513 | 37.1636 |
| Local-only | Local-only | 35.9888 | 35.9888 |
| Counts | Counts | 30.6008 | 41.6807 |

| Starting history | Active gain from switching the next updates to the floor | Decoder-only gain from switching |
|---|---:|---:|
| Ordinary | +4.650 [4.055, 5.293] | +15.943 [14.914, 17.055] |
| Floor | +3.181 [2.673, 3.714] | +12.521 [11.675, 13.426] |

Gains are millinats per target with paired 95% intervals resampling hosts and fixing the three seeds. Both starts pass the declared +5 millinat decoder-only margin and the −1 millinat active noninferiority rule. Holding the current field ordinary, the floor history retains an active gain of **79.833 [77.643, 82.093]**. The earlier history includes the learned model and its optimizer moments together. The experiment does not distinguish those two contributors. The separately trained local-only decoder still gives the lowest loss when memory is disabled.

At the start and end of the continuation, we check the original and restored checkpoints. Deterministic CUDA makes the direct and interrupted second updates identical in all 18 gate cells, including their predictions, gradients, parameters and moments. All 18 replay tasks completed in HPG array 55234858 with no Bala reservations. [Aggregate trajectories and intervals](DECODER_CREDIT_WARM_RESULTS.json)

## How much did memory itself change?

A fixed set of class coefficients still uses the current decoder’s score as one of its inputs. We reconstructed full-vocabulary predictions at the original cold endpoints and swapped the two distributions at inference on 3,889 targets over 32 archived hosts. With the old memory allocation and the floor-trained decoder, log loss improves by **79.383 [63.172, 94.247]** millinats per target. Replacing the memory allocation too changes that gain by **+0.012 [−0.036, +0.060]**. Replacing memory alone gives **−0.058 [−0.118, −0.004]**. The replay isolates the endpoint contributions within this reader.

The two branches have different geometries. The deployed prediction changes by **0.13860 nats** in mean KL across the cold endpoints. The branch-weighted decoder KL is **0.15154** and the branch-weighted memory KL is **0.00000716**. Their sum exceeds deployed KL by **0.01294**, which is the expected change in posterior branch ownership. This verifies how combining distributions can hide changes inside the model. These are checkpoint differences, with no comparison of new optimizer steps on this panel. [Geometry aggregate and swap controls](DECODER_CREDIT_GEOMETRY_RESULTS.json) · [Lean KL identity](BranchKL.lean)

The exact deployed KL also has a sparse formula. Start with the native KL weighted by the native mixture share. On tokens that either memory state can emit, replace each native term with its deployed mixture term. On every other token, both mixtures scale the native probability by the same factor, which cancels in the likelihood ratio. This works when memory weights change between checkpoints, provided the native mixture share at that context stays fixed. [Sparse KL identity in Lean](SparseOutputKL.lean) · [Axiom audit](sparse-output-kl-axioms.txt)

## One pass over new training documents

A second set of fits keeps the same starts, rate, update count and labeled bytes, while replacing the repeated training tape with one shuffled pass over 32,767 windows from 4,036 new hosts. Those windows use untouched row groups from the same pinned FineWeb-Edu shard. The seal audits prior fit and development text for normalized 64-byte and 13-word overlap. It also reserves separate row groups and host families for a new 220,621-target web evaluation. [Pinned training source](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/commit/fc9850dff5e2d0f8f776efe41b24a1c49556cfc5)

| Evaluation panel | Starting history | Active gain from the floor | Decoder-only gain from the floor |
|---|---|---:|---:|
| Archived web | Ordinary | +3.113 [2.566, 3.690] | +14.270 [13.212, 15.413] |
| Archived web | Floor | +2.282 [1.755, 2.831] | +11.174 [10.246, 12.148] |
| New web | Ordinary | +1.902 [1.428, 2.389] | +12.426 [11.477, 13.436] |
| New web | Floor | +1.031 [0.586, 1.479] | +9.383 [8.577, 10.244] |

Both starting histories pass the same criteria on both web panels. On the shared archive, the active switching gain is about 0.9–1.5 millinats smaller under new-document training. Absolute active perplexity is lower with the new-document training for all six arms on that archive. The intervention survives new data, while its measured incremental effect depends on which tape the model sees. These comparisons match bytes. Because the texts tokenize differently, the single-pass fit includes 3,946,461 next-token targets, while the replay exposures differ slightly across seeds. All 18 distinct-data tasks completed in HPG array 55235023 with no Bala use. [Seal and window audit](DECODER_CREDIT_DISTINCT_SEAL.json)

## Independent Census articles

The preassigned one-pass checkpoints were evaluated on **39,581 tokens in 34 U.S. Census Bureau articles published on 29 dates**. The roster was reserved before the warm scores were opened. Two of 36 reserved articles failed acquisition or body qualification. The tape passed the same document, publication-date and target minima as the court transfer. Exact overlap checks include the new training tape, prior development, and the earlier court panel. All three frozen scoring tasks completed in HPG array 55235201. Intervals resample publication dates with fixed paired seeds. [Official article listing](https://www.census.gov/library/stories.html) · [Full web and Census scorecard](DECODER_CREDIT_WARM_EXPANDED.json)

| Continued on | Starting history | Active gain from continuing the floor | Decoder-only gain from continuing the floor | Joint rule |
|---|---|---:|---:|---|
| New documents | Ordinary | −0.795 [−1.772, 0.327] | +9.531 [8.293, 10.969] | Miss |
| New documents | Floor | −1.369 [−2.222, −0.411] | +6.855 [5.790, 8.178] | Miss |
| Replayed documents | Ordinary | +1.141 [0.096, 2.308] | +13.230 [11.901, 14.504] | Pass |
| Replayed documents | Floor | +0.175 [−0.682, 1.126] | +10.248 [9.067, 11.318] | Pass |

Both matched starts pass the decoder-only margin after training on new documents, while both miss the active noninferiority rule. The active loss worsens in all three new-data seeds. With replayed documents, both starts pass because the primary active rule allows a small loss, and the native gain clears its margin. The Census result narrows the claim. Targeted credit consistently improves the standalone decoder in these experiments, while the effect on the combined predictor depends on the data and training history.

A suffix-support breakdown helps locate the discrepancy. On the Census test, 18,822 targets have a positive-depth suffix hit for the correct token. From the ordinary history after one pass over new documents, these hits contribute **−4.608** millinats to the active gain and the remaining tokens contribute **+3.813**. From the floor history the corresponding contributions are **−4.391** and **+3.022**. Both groups show better decoder-only loss. This is a post-result diagnostic. [Suffix-support aggregates](DECODER_CREDIT_CENSUS_SUPPORT.json)

![The original memory mixture shrinks the aggregate contribution from improved decoder predictions more than it shrinks the contribution from worsened predictions. The net changes sign from both starting checkpoints.](../demo/decoder-credit-census.png)

We then held the original per-token memory probabilities fixed and substituted the decoder from the floor continuation. The active change stayed **−0.795** millinats from the ordinary history and **−1.374** from the floor history. Substituting the updated memory allocation adds **+0.00011 [−0.00643, +0.00643]** and **+0.00485 [−0.00439, +0.01489]** respectively. From the ordinary start, tokens the new decoder predicted better account for **+35.19** millinats without memory and **+19.82** with original memory. Tokens it predicted worse account for **−25.66** without memory and **−20.62** with original memory. The gain shrinks more than the harm. The floor start shows the same mechanism. All three frozen swap tasks completed on HPG in array 55235624. [Full-vocabulary swaps and sign-group attribution](DECODER_CREDIT_CENSUS_ATTRIBUTION.json)

For any one token, adding the same nonnegative memory mass to both models preserves which model gives it more probability and shrinks the log difference. Across tokens, the size of this shrinkage varies. Lean verifies the pointwise bound and an explicit two-context example in which the average reverses. That is sufficient to explain the reversal with original memory held fixed. [Lean theorem and example](MixtureGain.lean) · [Axiom audit](mixture-gain-axioms.txt)

The continuation comparisons above isolate the next training field at a fixed starting history. The full floor history with floor continuation still has better active perplexity than ordinary history with ordinary continuation on Census (**23.41 vs. 25.38**). The separately trained local-only model still leads with memory disabled (**35.30 vs. 36.27** for floor throughout).
