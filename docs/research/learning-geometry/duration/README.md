# Fisher learned faster per update, but whitening caught up

**Use one-time whitening for this head when runtime matters.** Fisher reduced held-out loss faster over the first eight updates in all 12 paired seeds at matched predictive KL. At 256 updates, four times the earlier budget, we could no longer distinguish the final losses. In this implementation the dense Fisher run took 13.66 times as long. At equal elapsed time, whitening had lower loss.

![Held-out learning curves, paired gains and elapsed training times](results.png)

## Fresh-text result

The trial used 16,384 fresh training windows from 3,887 Web host families. Evaluation covered 98,304 next-token predictions from 384 other hosts. Each decoder learned its base weights on an older, separate training pool. Only the additional 64-parameter retrieval query learned on the new text. The same tokenizer, decoder design and update rule carried over. The new sample and seeds differ from the preceding 64-step trial.

Lower next-token negative log loss (NLL) is better. A positive gain in the table means Fisher saved loss relative to the whitened gradient. The 95% intervals use 24,000 bootstrap draws resampling both paired seeds and whole held hosts. The primary endpoint was step 256. The early comparison was the mean of steps 1–8. Other checkpoints are descriptive.

| Measurement | Fisher NLL | Whitened NLL | Fisher gain in millinats per token [95% interval] | Seeds favoring Fisher |
|---|---:|---:|---:|---:|
| Early mean, steps 1–8 | 3.745753 | 3.750095 | +4.342 [3.112, 5.744] | 12/12 |
| Step 8 | 3.740237 | 3.744654 | +4.417 [3.335, 5.628] | 12/12 |
| Step 64 | 3.737722 | 3.738524 | +0.803 [0.420, 1.241] | 12/12 |
| Step 128 | 3.737701 | 3.737900 | +0.199 [−0.015, 0.426] | 12/12 |
| **Step 256** | **3.737740** | **3.737662** | **−0.078 [−0.194, 0.028]** | **2/12** |
| Mean, steps 1–256 | 3.738056 | 3.738710 | +0.654 [0.391, 0.952] | 12/12 |

The frozen decoder scored 3.768492 nats per token. At step 256 Fisher saved 30.751 [26.732, 34.872] millinats per token over frozen and whitening saved 30.830 [26.872, 34.873]. Their final perplexities were 42.003 and 42.000. The registered test for a sustained Fisher gain failed. Ten seeds favored whitening at the end. Resampling only seeds gives a Fisher gap of [−0.132, −0.032], while resampling only hosts gives [−0.165, 0.012]. The primary crossed interval leaves the winner unresolved. This does not establish equivalence.

## Elapsed time

Both methods used the same sequence of training batches and matched the actual predictive KL of an Adam reference step at each update. Across all 3,072 paired updates, the largest discrepancy from that budget was below 2.11 × 10⁻¹² nats. Mean training movement was 0.0633 millinats per token per step. Held movement was measured separately, averaging 0.0646 for Fisher and 0.0619 for whitening.

| Query training budget | Fisher seconds | Whitened seconds | Paired time ratio [95% interval] |
|---|---:|---:|---:|
| 8 updates | 0.582 | 0.044 | 13.25× [13.23, 13.26] |
| 256 updates | 18.642 | 1.364 | 13.66× [13.64, 13.68] |

Times are arithmetic means of two synchronized passes per method per seed. Ratios are geometric means of paired ratios. Both execution orders gave similar results. When Fisher ran first, the two 256-step means were 18.652 and 1.365 seconds. When whitening ran first, they were 18.632 and 1.364 seconds. The clocks include feature extraction and KL matching. They exclude the shared decoder warm training (1.787 seconds per seed), reference budget generation (0.743 seconds), disposable warm-ups, data staging and held scoring.

**Same-time comparison.** At each seed's faster 256-step finish, Fisher had completed 18 updates and whitening 256. Whitening saved 0.525 [0.089, 0.972] millinats per token at that cutoff, with all 12 seed signs in its favor. At the faster eight-step finish, Fisher had yet to complete its first update. Whitening then saved 23.838 [21.098, 26.718] over the unchanged decoder. These comparisons use different numbers of training examples and different cumulative predictive movement. They answer a runtime question separately from the matched-step test.

These timings cover the implemented double-precision dense Fisher calculation and the one-time 8 × 8 input inverse on RTX PRO 6000 GPUs. They do not establish an inherent cost ratio for every Fisher implementation. The paired seeds share a corpus and the two jobs ran on the same node, so the timing intervals describe this run. Full-model training and other domains remain open.

[Study design and checks](METHOD.md) · [Aggregate estimates and curves](scores.json)

In the score file, paired arrays put Fisher first and whitening second. NLL and numerical residuals are in nats. Gains and KL variables marked mnat are in millinats per token. Clocks are in seconds. Seed effects follow 5201–5212. The order key identifies which method ran first. Step zero is the frozen decoder.
