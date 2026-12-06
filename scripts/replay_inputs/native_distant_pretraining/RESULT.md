# What a distant cache learns during next-byte pretraining

A small dot Transformer with a learned cache predicted held WikiText bytes better than the same-sized dot Transformer and a fixed cache. A product interaction gave a narrower gain over its matched affine control. The strongest equal-data predictor was a seven-byte-context count model. The cache addresses in this experiment are exact lexical matches, so the comparison measures learned reweighting and trust in a fixed candidate set.

## Matched held comparison

We used three paired seeds and 1,048,576 supervised bytes per fit. Each arm scored the same 290,912 targets from 60 publisher-test articles. The short dot decoder reads 97–128 bytes and the wide dot decoder reads 481–512. The six network arms use the same starting decoder weights. The main test uses the publisher's historical held split, which was used in other KAM work. Transfer tests the frozen checkpoints on two different publishers. [Protocol](PROTOCOL.md) · [Source and target receipt](tape-receipt.json) · [Derivation](METHODS.md)

| Arm | WikiText-103 | U.S. Senate | Gutenberg |
| --- | ---: | ---: | ---: |
| Short dot | 2.3375 | 2.8403 | 2.9219 |
| Wide dot | 2.4781 | 2.9755 | 3.0539 |
| Local cache | 2.3088 | 2.7610 | 2.8324 |
| Fixed distant cache | 2.1992 | 2.4489 | 2.6498 |
| Affine gate | 1.9412 | 1.9955 | 2.4609 |
| Product gate | 1.9362 | 2.0064 | 2.4618 |
| Selected byte count | 1.5214 | 2.2729 | 2.7569 |

| Paired NLL saved | WikiText-103 | U.S. Senate | Gutenberg |
| --- | ---: | ---: | ---: |
| Allocate 8 of 24 slots to distant evidence | +0.1096 [+0.0968, +0.1228] | +0.3121 [+0.2755, +0.3451] | +0.1827 [+0.1493, +0.2183] |
| Product over fixed distant cache | +0.2630 [+0.2415, +0.2850] | +0.4425 [+0.4181, +0.4669] | +0.1879 [+0.1523, +0.2294] |
| Product over affine | +0.0050 [+0.0037, +0.0061] | -0.0109 [-0.0125, -0.0091] | -0.0009 [-0.0045, +0.0024] |
| Product over wide dot | +0.5419 [+0.5059, +0.5779] | +0.9691 [+0.9071, +1.0267] | +0.5921 [+0.5016, +0.6896] |
| Wide over short dot | -0.1406 [-0.1449, -0.1362] | -0.1351 [-0.1464, -0.1224] | -0.1320 [-0.1402, -0.1224] |

NLL is next-byte negative log likelihood in nats, where lower is better. Paired effects are loss saved and include 95% intervals resampled over articles, Senate days, or books. The article intervals use the same paired seeds. The machine-readable table also gives sensitivity intervals that resample seeds.

## Why the two learned gates differ

The product gate saves **0.00496 [0.00372, 0.00609] nats/byte** over affine on held WikiText. All three seeds favor product, with the smallest gain **0.00094**. Its gain over the fixed distant cache is **0.2630 [0.2415, 0.2850]**. Both comparisons meet the registered mean threshold. The fixed-cache comparison reallocates 8 of 24 slots to distant values and saves **0.1096 [0.0968, 0.1228]**, including **0.3972** on the 88,958 targets that the combined bank supports exclusively through its distant values.

The small product-versus-affine gain comes from reducing overcommitment. On the 58,649 targets that neither part of the combined bank supports, product saves **0.0986** nats/byte over affine. On targets with support it loses **0.0187**, and it loses **0.0306** on distant-only support. A cache can help dramatically once it has the answer and still harm the places where it has no correct value. Relative to the better absolute loss of the count reference, the product model remains **0.4149** nats/byte behind, or **6.93** versus **4.58** in byte perplexity.

Moving the same mass from correct distant values to wrong ones increases product-arm loss by **0.4702 [0.4634, 0.4770] nats/edited byte** across **176,755** matched edit targets. Moving that dose between wrong values produces zero measured mean change. Returning the original value mass restores predictions within the registered numerical tolerance. The comparison fixes the candidates and weights, so it identifies causal use of values in the read. Turning cache weight off entirely raises the product run's loss from **1.9362** to **2.5656**, versus **2.3375** for independently trained short dot. Joint training allocates some predictive work to the external bank. [Held stratified scores](result.json)

A wider dot decoder is weaker under this small from-scratch budget, saving **−0.1406 [−0.1449, −0.1362]** versus short dot in this test. The earlier frozen models trained by others did benefit from wider native attention. The pilot varies native input length and therefore the position coordinates used by each trained reader. A compute-equal and position-matched confirmation needs a stronger learning budget. [Earlier frozen-model result](../distant_local_read/RESULT.md)

## Transfer to books and Senate debates

The original checkpoints scored 32,768 bytes per cohort, with eight Gutenberg books and eight dated U.S. Senate issues. The exact audit scanned **63,995,904** offsets in the training windows and found zero shared 128-byte transfer suffixes. The Senate extraction uses page geometry to preserve column order and removes explicit publisher wrappers in both sources. This leaves some typography and line-wrapping artifacts. [Transfer protocol](transfer/SOURCE_PROTOCOL.md) · [Selection and extraction receipt](transfer/clean-receipt.json) · [Overlap and tape receipt](transfer/tape-receipt.json)

The gain over a fixed distant read transfers to both cohorts. In books, the product-versus-affine score is **−0.00089 [−0.00452, 0.00243]** nats/byte. In the Senate, the affine gate leads by **0.01087 [0.00912, 0.01245]**. The product variant again loses less on unsupported targets, and the affine variant's gains on supported targets more than offset it in the Senate. Both learned readers beat the unchanged WikiText-trained count reference on these external cohorts. On the historical WikiText role, the count reference remains best.

The causal value test transfers. Taking matched probability mass from distant correct values in the product arm costs **0.5414 [0.5021, 0.5829]** nats per edited byte in the Senate, and **0.7254 [0.7056, 0.7458]** in books. The corresponding sample sizes are **20,378** and **20,822**. The wrong-value sham stays zero and restoration passes in both. [Transfer estimates](transfer/result.json)

## What a constant gate explains

A single reserve selected on WikiText validation for the original fixed body and fixed vote lands between **0.532 and 0.553** across seeds. Increasing the original 0.10 reserve to these values recovers **0.2040** nats/byte on held WikiText, about **78%** of the full product-versus-fixed gain. The full product system still saves **0.0590 [0.0552, 0.0630]** over that stronger baseline. The corresponding full-system gains over the tuned fixed comparator are **0.0960 [0.0912, 0.1008]** for the Senate and **0.0552 [0.0480, 0.0624]** for Gutenberg.

On the frozen product-trained decoder, the dynamic gate saves **0.0415** nats/byte on WikiText over a dev-tuned constant using the same learned vote. That controlled gain is **0.0421** in the Senate and **0.0180** in books. With the product gate held fixed, changing from the fixed record weights to the learned ones saves **0.0442**, **0.0431**, and **0.0343** in the same order. These contrasts share states and can interact, so their magnitudes cannot simply be added. Installing the original controller and fixed vote on the decoder trained with the product head makes it worse than the original fixed-body system in all three cohorts. The improvement primarily depends on the readout and controller in these frozen interventions. [Supplementary protocol](GATE_AUDIT_PROTOCOL.md) · [Crossed estimates and intervals](gate-audit.json)


## What is visible in the representations?

On a shared validation sample, the gates move from about 10% memory allocation to 53% for product and 60% for affine. Nearest-neighbor agreement in the 64-dimensional activations gives no advantage for the learned gates over the fixed cache in separating support types at the final checkpoint. The plotted two-dimensional view preserves about 37% of the product arm's full-space nearest neighbors. [Geometry and reliability plots](GEOMETRY.md)

Six Lean theorems check the scalar gate derivative, its monotonicity under fixed predictions, and a weighted finite-panel obstruction for any positive constant gate. These statements describe the probability mixture independently of the training results. [Derivative proofs](GateSensitivity.lean) · [Panel criterion](GateCriterion.lean) · [Axiom audits](gate-lean-verification.txt)

## Resources and interpretation

HiPerGator used 18 matched L4 fits, independent held and transfer arrays, and CPU source and representation checks. This study used zero Bala GPUs. The training receipts include measured optimizer time distinct from job elapsed time. A pilot at 82,944 decoder weights and at most 10 readout weights and one million supervised bytes per fit cannot adjudicate large-scale pretraining or semantic retrieval. The supported result is transfer of a learned readout and trust policy on a causal lexical bank. Its product parametrization has a small in-domain advantage and no consistent external advantage over affine. [Slurm receipts](hpg-receipts.txt) · [Reproduction](REPRODUCTION.md) · [CPU replay digests](CPU-REPLAY.txt)
