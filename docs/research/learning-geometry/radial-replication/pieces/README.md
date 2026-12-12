# Pooling recent word fragments helps small decoders predict the next token

**Both decoders passed the [planned test](PLAN.md) at one training budget.** On PubMed, the dot model went from predicting the next token correctly 20.80% of the time to 28.35%. The radial model went from 21.18% to 28.45%. Both also improved on news and on two sources outside the training stream. The largest change came from how we represented the input. Both attention rules benefited.

![Loss saved per token across all positions, eligible positions and repeated fragments](pieces.png)

Pooling reduced average loss relative to raw input in every paired start on every panel. Giving the decoder the same number of pieces taken from just before the fragment instead raised average loss on all eight decoder and source combinations. That control preserves the length cue and amount of mixing. It changes recency as well as fragment identity, so this experiment cannot separate a general benefit of nearby tokens from one specific to word structure.

## How much did the decoder gain?

Each cell gives mean loss saved in nats per token followed by the adjusted one-sided lower bound in parentheses. Higher favors pooling. Both comparisons cleared zero for every source. The smallest raw saving exceeded the planned 0.001 minimum.

| Source | Dot vs raw | Dot vs earlier pieces | Radial vs raw | Radial vs earlier pieces |
|---|---:|---:|---:|---:|
| News | .3035 (.2849) | .3545 (.3359) | .2922 (.2785) | .3505 (.3310) |
| PubMed | .3576 (.3515) | .4134 (.4069) | .3465 (.3412) | .4096 (.4037) |
| XSum | .2497 (.2344) | .3092 (.2971) | .2429 (.2257) | .3075 (.2913) |
| arXiv | .2042 (.1650) | .2554 (.2150) | .1986 (.1605) | .2540 (.2086) |

On repeated PubMed fragments the dot model saved 1.076 nats when the previous occurrence had the same continuation and 0.385 when it differed. Radial saved 1.037 and 0.368 respectively. This split uses the answer and is descriptive. Even positions where the input was left unchanged improved by 0.044 to 0.078 nats across sources and decoders. Earlier positions can still affect them through attention, and training changed the weights.

These are small, two-layer models at a single training budget on previously examined panels. The comparison holds targets and parameter count fixed. Pooling adds operations. We did not establish an advantage for radial attention, a benefit at convergence or an improvement on a sealed test.

## Next-token scorecard

| Source | Decoder | Input | NLL | Perplexity | Top-1 accuracy |
|---|---|---|---:|---:|---:|
| News | Dot | Raw | 5.05052 | 156.103 | 10.26% |
| News | Dot | Pooled | 4.74706 | 115.245 | 16.17% |
| News | Dot | Earlier pieces | 5.10157 | 164.280 | 10.70% |
| News | Radial | Raw | 5.01580 | 150.777 | 10.78% |
| News | Radial | Pooled | 4.72359 | 112.571 | 16.50% |
| News | Radial | Earlier pieces | 5.07410 | 159.828 | 11.06% |
| PubMed | Dot | Raw | 4.15678 | 63.866 | 20.80% |
| PubMed | Dot | Pooled | 3.79919 | 44.665 | 28.35% |
| PubMed | Dot | Earlier pieces | 4.21262 | 67.534 | 21.28% |
| PubMed | Radial | Raw | 4.13879 | 62.727 | 21.18% |
| PubMed | Radial | Pooled | 3.79229 | 44.358 | 28.45% |
| PubMed | Radial | Earlier pieces | 4.20188 | 66.812 | 21.47% |
| XSum | Dot | Raw | 5.37240 | 215.380 | 9.90% |
| XSum | Dot | Pooled | 5.12269 | 167.786 | 14.79% |
| XSum | Dot | Earlier pieces | 5.43194 | 228.592 | 10.24% |
| XSum | Radial | Raw | 5.34724 | 210.028 | 10.27% |
| XSum | Radial | Pooled | 5.10435 | 164.737 | 14.99% |
| XSum | Radial | Earlier pieces | 5.41188 | 224.052 | 10.50% |
| arXiv | Dot | Raw | 5.31178 | 202.711 | 12.07% |
| arXiv | Dot | Pooled | 5.10761 | 165.274 | 16.27% |
| arXiv | Dot | Earlier pieces | 5.36302 | 213.368 | 12.34% |
| arXiv | Radial | Raw | 5.30355 | 201.050 | 12.21% |
| arXiv | Radial | Pooled | 5.10494 | 164.834 | 16.31% |
| arXiv | Radial | Earlier pieces | 5.35889 | 212.490 | 12.38% |

## What changes at a token?

Suppose the observed pieces are [A, B, C, D, E], and C, D, E are pieces of a word. The raw model embeds E. The pooled model uses E plus shifted embeddings of D and C. The control uses E plus shifted embeddings of B and A. Both sums are divided by the square root of three. The shift rolls embedding coordinates by 38 for the nearer piece and 76 for the farther one. The same rule extends to five observed pieces. Every input keeps the original position vector, target, vocabulary and sequence length.

The detector uses only token bytes observed up to each prediction, with no lookahead. It accepts consecutive alphabetic pieces and allows trailing whitespace on the last. It excludes pieces that contain internal spaces, and leaves the raw embedding in place if either arm lacks history. It is a proxy for word fragments rather than a linguistic segmentation. A multi-piece summary can discard useful information about the current token as well as provide older context.

The synthetic study gave the decoder exact name boundaries and changed only the last embedding of each name. In real text this causal rule can fire partway through a word, at many successive positions. The two results measure different interventions. Neither one establishes an advantage for a learned tokenizer.

## Data and measures

We used one pass over 16,384 news and 16,384 PubMed article prefixes, 150 next-token targets each. Each architecture and input condition used nine matched starts. All four evaluation sets had been examined in earlier experiments. News and PubMed each contribute 4,096 prefixes, XSum and arXiv each contribute 2,048. Results are over the first 150 prediction positions per prefix. Each model is evaluated on 1,843,200 targets. XSum and arXiv test source shifts relative to this training stream. They do not test an unseen vocabulary.

The repeated subset requires a matching sequence of token IDs ending at least 16 positions before the current position. It contains 24,512 news, 36,554 PubMed, 9,455 XSum and 21,467 arXiv targets. Repetition does not imply the same continuation. Subgroup membership can correlate with subject, frequency and other properties. These are descriptive diagnostics.

Perplexity is the exponential of mean negative log likelihood in nats per target. Accuracy is the fraction whose highest-scoring token equals the target. The paired uncertainty calculation resamples starts and 64 contiguous blocks per panel, retaining input conditions together. The 16 lower bounds use .05/16 quantiles of 20,000 draws and condition on one training order and tokenizer.

## Audit and replay

From this directory with NumPy and Matplotlib, run `python analyze.py > results.log`, `python bounds.py`, `python table.py` and `python plot.py`. The [aggregate](aggregate.npz) includes block sums and denominators. In [results](results.log), model 0 is dot and 1 is radial. Panel order follows the table above. A draft divided the bootstrap block weights by 64 twice. The published calculation uses block multiplicities with a fixed panel denominator. A separate weighted average reproduced all 16 corrected bounds.

The [audit](audit.log) covers 54 fits, exact replication of raw training traces and 108 checkpoint hashes, and independent per-token checks. See [prefix checks](fixture.log) and [fragment checks](independent.log). The training and extraction scripts document the original experiment and require the private sibling data directories, tokenizer, per-article tensors and earlier training receipts. The aggregate replay does not require them.
