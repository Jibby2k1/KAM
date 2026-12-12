# The timing preference follows the reader

**Swap token embeddings between two differently trained models. Which one will still prefer to combine nearby pieces immediately?** On the final checkpoint, the average preference followed the rest of the model in all four decoder and dataset comparisons. We call that part the reader. It contains the positional embeddings, both transformer blocks, final normalization and vocabulary projection. This experiment cannot narrow the effect to attention alone.

![Training trajectories with original and swapped tables](learning-swaps.png)

The reader received **93.7–93.9% of the difference in timing preference** at update 1,024 under the two possible orders of swapping components. This percentage describes the separation of two trained models on a diagnostic. It does not measure the fraction of the ordinary perplexity improvement caused by the reader.

## How to read the experiment

The [earlier intervention](../piece-holdout/README.md) showed that changing one decision at inference could help or hurt depending on training. Here, C means that the decoder trained to combine the current and preceding pieces when a fragment detector fires. D means it trained to defer the decision by one token. Both rules combine the two pieces ending at the position of application.

To measure **preference**, change only the current decision and subtract the loss of immediate mixing from the loss of delayed mixing. Average that difference equally over histories formed with either rule. A positive result favors immediate mixing. We repeated this with each of four pairings of the two learned embedding tables and the two readers. Each pairing recomputes the whole context, with no additional training.

The first checkpoint with opposite mean preferences in the original models on both panels, persisting at every later measured step, was **128 updates** for both architectures. The dot models already leaned in opposite directions at step 32 on XSum. On arXiv they both leaned slightly toward immediate mixing at that point. This comparison uses seven observations of training time, so it cannot identify the exact transition step. The criterion concerns means. It does not require every seed to cross at the same time.

### Worked example with dot attention on XSum

The first letter in each cell identifies the table and the second identifies the reader. Entries are nats per target at the final checkpoint.

| Table | Immediate reader | Delayed reader |
|---|---:|---:|
| Immediate | CC +0.50070 | CD −0.07727 |
| Delayed | DC +0.45947 | DD −0.11078 |

Keep the delayed table and exchange the delayed reader for the immediate reader. Preference rises by 0.45947 − (−0.11078) = 0.57025. With the immediate table the same exchange gives 0.57797. Averaging these two changes gives the reader 0.57411. Doing the same with the tables gives 0.03737. The sum is 0.61148, the original gap up to rounding. Reader credit divided by this gap is 93.9%.

## Final comparisons

The signed credits and hybrid cost use nats per target. Negative table minus reader means the reader received more credit. The intervals use 40,000 paired resamples over nine starts and 64 contiguous blocks of eight articles per source, with a two-sided 95% Bonferroni adjustment over four tests.

| Decoder | Source | Table | Reader | Table minus reader [adjusted interval] | Negative starts | Hybrid cost |
|---|---|---:|---:|---:|---:|---:|
| Dot | XSum | +0.03737 | +0.57411 | -0.53674 [-0.55193, -0.52167] | 9/9 | -0.00170 |
| Dot | arXiv | +0.03371 | +0.50146 | -0.46774 [-0.48796, -0.44619] | 9/9 | -0.00297 |
| Radial | XSum | +0.03738 | +0.57918 | -0.54180 [-0.55700, -0.52662] | 9/9 | -0.00189 |
| Radial | arXiv | +0.03372 | +0.50574 | -0.47202 [-0.49047, -0.45189] | 9/9 | -0.00269 |

All four comparisons passed the [planned reader test](PLAN.md). At least eight favorable starts and an adjusted interval excluding zero were required. Swapping the reader had to give the same direction with each table. Both directions were positive on all panels, ranging from +0.49608 to +0.58303. The interaction, the change in the reader effect between tables, ranged from +0.00769 to +0.01076.

We also checked whether recombining the two models broke their predictions. Hybrid cost compares average loss of the two crossed models with that of the two original models, with each evaluated over all four history and current decisions. Each cost was below the 0.05 limit and slightly negative. This particular check cannot guarantee that every hybrid input is familiar. These matched models began with the same parameters. The result need not hold between independently initialized readers.

### Ordinary next-token performance on these subsets

These are native predictions using each model’s own table, reader and input rule throughout. Perplexity is the exponential of mean loss across starts and targets.

| Decoder | Panel | Immediate NLL | Delayed NLL | Immediate PPL | Delayed PPL |
|---|---|---:|---:|---:|---:|
| Dot | XSum | 5.10741 | 5.35220 | 165.24 | 211.07 |
| Dot | arXiv | 5.12015 | 5.36896 | 167.36 | 214.64 |
| Radial | XSum | 5.08194 | 5.33384 | 161.09 | 207.23 |
| Radial | arXiv | 5.11754 | 5.36087 | 166.92 | 212.91 |

This analysis used the first 512 prefixes from each **previously examined** XSum and arXiv panel. Each contributes 76,800 targets per model. We did not use the separate 4,096-article replication for decisions here. The models each trained on a single order of 4,915,200 news and PubMed targets. No comparison here establishes superiority of one attention rule or a benefit at larger scales.

## What happened to the embeddings?

![Movement of ordinary and shifted pairwise cosine similarities during training](embedding-motion.png)

The embeddings did change. For the 256 most frequent training token IDs, we computed all pairwise cosine similarities, then repeated the calculation after shifting the earlier vector by 38 coordinates as the mixing operation does. Each plotted point averages the root mean square change of matrix entries over nine starts. At update 1,024 the dot models differed by 0.00503 in ordinary similarity and 0.00500 in shifted similarity. The radial values were 0.00498 and 0.00496. A similar magnitude does not imply that the two matrices changed in the same direction.

Ordinary cosine similarities are blind to a common rotation. Shifted comparisons can detect rotations that do not commute with the shift. [Worked example and six Lean results](THEORY.md) explain exactly which invariance holds and why the two credits sum to the preference gap. The intervention, rather than the size of the geometric change, supports the reader attribution.

## Evidence and replay

- [Preference by event and native loss](conditions.csv) covers the four transitions and all positions. Off and on mean both decisions agree. Onset and offset mean the detector switched on or off. Native loss is defined only for the original pairings.
- [Full checkpoint comparison](checkpoints.csv) includes both swap directions, interaction and hybrid cost. [Embedding comparisons](geometry.csv) report both similarity measures.
- [Checks](checks.log) cover 18 one-GPU tasks, 36 exact training and XSum prediction replays and 18,432 final block and event totals compared independently with earlier per-token losses. [CPU fixtures](fixture.log) verify self-swaps and parameter isolation. [Independent aggregate audit](verification.log) checks all condition means and intervals.
- Run `python analyze.py`, `python tables.py`, `python verify.py` and `python plot.py` from this directory with NumPy and Matplotlib to replay the aggregates. The block sums follow decoder, seed, checkpoint, source, table, reader, history, present, block and event in that order. Training and independent comparisons to previous runs require the original private data and receipts.
