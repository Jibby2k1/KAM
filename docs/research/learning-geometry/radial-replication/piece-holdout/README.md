# Local mixing transfers to new articles, but the reader must learn its timing

**Immediate mixing beat delayed mixing, raw input and an always-on two-piece window in next-token loss on both fresh article panels.** On XSum, the dot decoder's perplexity fell from 216.20 with raw input to 166.73 with the immediate rule. On arXiv it fell from 207.63 to 163.70. The radial decoder showed a similar pattern. Both decoders passed all six registered tests on both sources. Neither attention rule has an established advantage over the other here.

![Contribution of the three switches and the reversal with different training rules](switches.png)

The surprising result is on the right. Take a decoder trained to mix one token late and fix just the current decision at inference. **Its predictions get worse.** In the dot XSum example, perplexity rises from 213.56 to 237.64. The same immediate input helps a model trained to use it. This explains why a large contribution from the current position can coexist with a dependence on learning.

One tradeoff remains. On arXiv the immediate rule beat the always-on window on log loss but trailed slightly on top-one accuracy. Dot scored 16.28% versus 16.35% and radial scored 16.29% versus 16.39%. No accuracy superiority test was registered.

## Three switches and one prediction

A local mixing rule looks for adjacent alphabetic pieces. When it fires, the input is the current embedding plus a coordinate-shifted previous embedding, divided by the square root of two. Otherwise it is the current embedding alone. **C** applies the decision immediately. **D** delays the decision by one token. The pieces being combined always end at the current position. [Earlier experiment and count identity](../piece-timing/README.md).

Each three-letter code describes the training rule, the rule at previous positions and the rule at the current position, in that order. CCC and DDD are ordinary next-token predictions by separately trained models. To compute CCD, keep the weights and previous positions of CCC, then apply the delayed rule just at the current position. Repeat this independently for each target, so a patched position never enters the next target's history. At each layer the current query sees the original history keys and values and its own recomputed key and value.

There are six ways to switch all three letters from D to C. Along each path the three successive reductions in loss telescope to the total gain. We average each switch's reduction across the six paths. A switch receives one third of its credit from going first, one third from going last and one sixth from each of the two possible middle cases. For example,

    present = (2 × (CCD − CCC) + (CDD − CDC)
               + (DCD − DCC) + 2 × (DDD − DDC)) / 6

Here each code denotes a loss. A positive value means a saving. Contributions can be negative or larger than the total. This decomposition depends on the choice of interventions and equal weighting of paths. Some switches present unfamiliar inputs to the model. Training credit includes all changes to the learned weights, including the embedding table.

[Lean source](MixCredit.lean) and [axiom audit](proof.log) check the sum identity, the majority contrast, a zero-effect condition and a lower bound for the present contribution. These are algebraic statements about eight real numbers. They do not prove the measured effects.

## Data and comparison rules

The [intake](INTAKE.md) selected 2,048 XSum and 2,048 arXiv articles outside the earlier panels with 150 targets each. This gives 307,200 targets per source. We checked document digests, XSum IDs and overlapping 32-token windows against the specified reference sets, including the neural training prefixes. [Screen audit](audit.log). The articles are new to these comparisons. Both collections have been used before.

We used two-layer, width-192 models with 1,711,806 parameters, one training order over 4,915,200 news and PubMed targets, and nine matched starts per decoder. Raw keeps the original embeddings. Fixed two combines adjacent pieces everywhere after the first position. Each score averages starts before converting mean log loss to perplexity. Earlier training data, tokenization and budget are held fixed. Neither inference time nor training cost is matched.

## Registered tests

Losses are in nats per token. Delay, Raw and Fixed two give the respective baseline loss minus CCC. Present majority tests twice the present contribution minus total gain. Training and history test the corresponding signed contributions. The [plan](PLAN.md) requires at least 0.10 mean saving over delay and eight favorable starts for the primary comparison. Raw, Fixed two and present majority also require eight favorable starts. Every test requires a positive lower endpoint, with a common result requiring success in all four decoder and source combinations.

Intervals use 40,000 paired bootstrap draws of starts and 64 contiguous article blocks per source with two-sided 95% Bonferroni adjustment over 24 contrasts. These intervals do not cover uncertainty over different training orders, tokenizers or model sizes.
| Decoder | Source | Contrast | Mean | Adjusted interval | Positive starts | Pass |
|---|---|---|---:|---:|---:|---|
| Dot | XSum | Delay | +0.24751 | [+0.22584, +0.26328] | 9/9 | yes |
| Dot | XSum | Raw | +0.25982 | [+0.23811, +0.28474] | 9/9 | yes |
| Dot | XSum | Fixed two | +0.18921 | [+0.14803, +0.22255] | 9/9 | yes |
| Dot | XSum | Present majority | +0.15156 | [+0.13221, +0.17399] | 9/9 | yes |
| Dot | XSum | Training | +0.03450 | [+0.01285, +0.05032] | 8/9 | yes |
| Dot | XSum | History | +0.01348 | [+0.00968, +0.01879] | 9/9 | yes |
| Dot | arXiv | Delay | +0.24898 | [+0.22847, +0.27449] | 9/9 | yes |
| Dot | arXiv | Raw | +0.23770 | [+0.21268, +0.26316] | 9/9 | yes |
| Dot | arXiv | Fixed two | +0.10508 | [+0.09036, +0.12119] | 9/9 | yes |
| Dot | arXiv | Present majority | +0.15907 | [+0.12099, +0.18483] | 9/9 | yes |
| Dot | arXiv | Training | +0.03499 | [+0.01518, +0.06382] | 9/9 | yes |
| Dot | arXiv | History | +0.00996 | [+0.00760, +0.01287] | 9/9 | yes |
| Radial | XSum | Delay | +0.25381 | [+0.23670, +0.26992] | 9/9 | yes |
| Radial | XSum | Raw | +0.26041 | [+0.23755, +0.28288] | 9/9 | yes |
| Radial | XSum | Fixed two | +0.19887 | [+0.17303, +0.23265] | 9/9 | yes |
| Radial | XSum | Present majority | +0.14485 | [+0.12250, +0.16757] | 9/9 | yes |
| Radial | XSum | Training | +0.04129 | [+0.02211, +0.05784] | 9/9 | yes |
| Radial | XSum | History | +0.01319 | [+0.01047, +0.01689] | 9/9 | yes |
| Radial | arXiv | Delay | +0.24329 | [+0.22197, +0.27028] | 9/9 | yes |
| Radial | arXiv | Raw | +0.23193 | [+0.20641, +0.25399] | 9/9 | yes |
| Radial | arXiv | Fixed two | +0.10024 | [+0.07459, +0.12233] | 9/9 | yes |
| Radial | arXiv | Present majority | +0.16240 | [+0.12886, +0.18914] | 9/9 | yes |
| Radial | arXiv | Training | +0.02946 | [+0.01147, +0.05442] | 9/9 | yes |
| Radial | arXiv | History | +0.01098 | [+0.00840, +0.01439] | 9/9 | yes |

## Where the loss changed

The present input received 78.5–83.4% of the total gain under the six-order average. That percentage cannot be interpreted as the gain available from replacing a trained model's input at inference. The last two columns give the two one-position interventions under each model's own history. A negative saving means worse predictions.

| Decoder | Source | Training | History | Present | Present share | CCC to CCD cost | DDD to DDC saving |
|---|---|---:|---:|---:|---:|---:|---:|
| Dot | XSum | +0.03450 | +0.01348 | +0.19954 | 80.6% | +0.50548 | -0.10688 |
| Dot | arXiv | +0.03499 | +0.00996 | +0.20402 | 81.9% | +0.47271 | -0.06555 |
| Radial | XSum | +0.04129 | +0.01319 | +0.19933 | 78.5% | +0.50764 | -0.10970 |
| Radial | arXiv | +0.02946 | +0.01098 | +0.20285 | 83.4% | +0.47332 | -0.06867 |

### Does the reversal persist under identical earlier inputs?

This is an exploratory check after the registered analysis. Each number measures the loss saved by switching just the present input from delayed to immediate. Fix the earlier input rule within each row. The preferred present rule reversed with training in all nine paired starts in every row. The result is descriptive and the rows share starts.

| Decoder | Source | History | Current-trained | Delay-trained | Difference | Starts with reversal |
|---|---|---|---:|---:|---:|---:|
| Dot | XSum | C | +0.50548 | -0.10793 | +0.61341 | 9/9 |
| Dot | XSum | D | +0.50795 | -0.10688 | +0.61483 | 9/9 |
| Dot | arXiv | C | +0.47271 | -0.06515 | +0.53786 | 9/9 |
| Dot | arXiv | D | +0.47497 | -0.06555 | +0.54052 | 9/9 |
| Radial | XSum | C | +0.50764 | -0.11054 | +0.61818 | 9/9 |
| Radial | XSum | D | +0.51061 | -0.10970 | +0.62030 | 9/9 |
| Radial | arXiv | C | +0.47332 | -0.06798 | +0.54130 | 9/9 |
| Radial | arXiv | D | +0.47576 | -0.06867 | +0.54443 | 9/9 |

### Trigger transitions

These descriptive means show a cancellation. The training contribution is positive when mixing switches on and negative when it switches off. For dot on XSum, those contributions are +0.322 and −0.271 nats per target, respectively. The average training contribution alone hides this pattern. Present credit is zero up to rounding when the two rules make the same decision.

| Decoder | Source | Event | Targets | Total | Training | History | Present |
|---|---|---|---:|---:|---:|---:|---:|
| Dot | XSum | Both off | 108,855 | +0.07639 | +0.06646 | +0.00994 | +0.00000 |
| Dot | XSum | Turns off | 69,849 | +0.17923 | -0.27113 | +0.01220 | +0.43816 |
| Dot | XSum | Turns on | 70,749 | +0.76882 | +0.32176 | +0.01324 | +0.43383 |
| Dot | XSum | Both on | 57,747 | +0.01400 | -0.00801 | +0.02201 | +0.00000 |
| Dot | arXiv | Both off | 106,914 | +0.11640 | +0.10253 | +0.01388 | +0.00000 |
| Dot | arXiv | Turns off | 69,651 | +0.19753 | -0.22975 | +0.00228 | +0.42500 |
| Dot | arXiv | Turns on | 70,525 | +0.65735 | +0.18303 | +0.00535 | +0.46897 |
| Dot | arXiv | Both on | 60,110 | +0.06527 | +0.04795 | +0.01732 | +0.00000 |
| Radial | XSum | Both off | 108,855 | +0.08953 | +0.08003 | +0.00950 | +0.00000 |
| Radial | XSum | Turns off | 69,849 | +0.18758 | -0.26185 | +0.01186 | +0.43757 |
| Radial | XSum | Turns on | 70,749 | +0.76045 | +0.31380 | +0.01316 | +0.43350 |
| Radial | XSum | Both on | 57,747 | +0.02286 | +0.00105 | +0.02181 | +0.00000 |
| Radial | arXiv | Both off | 106,914 | +0.10753 | +0.09421 | +0.01332 | -0.00000 |
| Radial | arXiv | Turns off | 69,651 | +0.19628 | -0.23541 | +0.00430 | +0.42739 |
| Radial | arXiv | Turns on | 70,525 | +0.65020 | +0.18202 | +0.00670 | +0.46149 |
| Radial | arXiv | Both on | 60,110 | +0.06183 | +0.04224 | +0.01959 | +0.00000 |

## Full next-token scores

CCC and DDD are the native trigger runs. Other three-letter codes are interventions, each evaluated independently at the next prediction position.

| Decoder | Source | Rule | NLL | PPL | Accuracy |
|---|---|---|---:|---:|---:|
| Dot | XSum | Raw | 5.37620 | 216.20 | 9.85% |
| Dot | XSum | Fixed two | 5.30559 | 201.46 | 14.31% |
| Dot | XSum | CCC | 5.11639 | 166.73 | 14.56% |
| Dot | XSum | CCD | 5.62186 | 276.40 | 9.12% |
| Dot | XSum | CDC | 5.13363 | 169.63 | 14.43% |
| Dot | XSum | CDD | 5.64158 | 281.91 | 9.00% |
| Dot | XSum | DCC | 5.46259 | 235.71 | 10.05% |
| Dot | XSum | DCD | 5.35465 | 211.59 | 11.06% |
| Dot | XSum | DDC | 5.47078 | 237.64 | 9.99% |
| Dot | XSum | DDD | 5.36390 | 213.56 | 10.98% |
| Dot | arXiv | Raw | 5.33576 | 207.63 | 12.02% |
| Dot | arXiv | Fixed two | 5.20314 | 181.84 | 16.35% |
| Dot | arXiv | CCC | 5.09806 | 163.70 | 16.28% |
| Dot | arXiv | CCD | 5.57077 | 262.64 | 11.01% |
| Dot | arXiv | CDC | 5.11546 | 166.58 | 16.02% |
| Dot | arXiv | CDD | 5.59043 | 267.85 | 10.76% |
| Dot | arXiv | DCC | 5.41055 | 223.76 | 12.27% |
| Dot | arXiv | DCD | 5.34540 | 209.64 | 12.66% |
| Dot | arXiv | DDC | 5.41259 | 224.21 | 12.24% |
| Dot | arXiv | DDD | 5.34704 | 209.99 | 12.63% |
| Radial | XSum | Raw | 5.35109 | 210.84 | 10.20% |
| Radial | XSum | Fixed two | 5.28954 | 198.25 | 14.51% |
| Radial | XSum | CCC | 5.09067 | 162.50 | 14.85% |
| Radial | XSum | CCD | 5.59832 | 269.97 | 9.35% |
| Radial | XSum | CDC | 5.10883 | 165.48 | 14.71% |
| Radial | XSum | CDD | 5.61944 | 275.73 | 9.21% |
| Radial | XSum | DCC | 5.44750 | 232.18 | 10.28% |
| Radial | XSum | DCD | 5.33696 | 207.88 | 11.33% |
| Radial | XSum | DDC | 5.45418 | 233.73 | 10.22% |
| Radial | XSum | DDD | 5.34448 | 209.45 | 11.27% |
| Radial | arXiv | Raw | 5.32725 | 205.87 | 12.14% |
| Radial | arXiv | Fixed two | 5.19557 | 180.47 | 16.39% |
| Radial | arXiv | CCC | 5.09533 | 163.26 | 16.29% |
| Radial | arXiv | CCD | 5.56865 | 262.08 | 11.03% |
| Radial | arXiv | CDC | 5.11466 | 166.44 | 15.99% |
| Radial | arXiv | CDD | 5.59041 | 267.85 | 10.74% |
| Radial | arXiv | DCC | 5.40500 | 222.52 | 12.33% |
| Radial | arXiv | DCD | 5.33703 | 207.89 | 12.74% |
| Radial | arXiv | DDC | 5.40729 | 223.03 | 12.29% |
| Radial | arXiv | DDD | 5.33862 | 208.23 | 12.69% |

## Verification and replay

Before scoring the new articles, each job required exact hashes at six training checkpoints, the full training loss and gradient norm sequences and predictions on the old XSum panel for all four models. All hashes were checked again locally. The [numerical audit](replay.log) also checks sham edits and identical decisions. [CPU tests](fixture.log) compare the intervention with separate full passes for each target using training examples.

With NumPy and Matplotlib, run `python analyze.py`, `python check.py` and `python plot.py` here. The aggregate stores sums by decoder, seed, source, condition, event, article block and metric. The independent check recomputes the attribution with subset weights. The model and screening scripts require private article tensors, receipts and the original tokenizer. No article text or identifiers are included.
