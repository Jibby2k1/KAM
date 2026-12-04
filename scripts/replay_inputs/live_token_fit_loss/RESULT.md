# Fit loss kept falling across four saved updates

On fixed training batches, cross-entropy fell at each saved age for both top-four adapters in all three paired seeds. From update 64 to 256, the decrease on the verification batches was **0.04754–0.05354 nats per token**. The equal-fit rule verified all three linear–SiLU pairs at **update 128 in both arms**. There were zero verified pairs at different update counts. [Protocol](PROTOCOL.md) · [Aggregate receipt](fit-probe.safe.json)

![Four-age cross-entropy and forward KL trajectories by seed, with the equal-fit verification intervals](../../../docs/demo/media/live-token-fit-probe.png)

## Cross-entropy on fixed inputs

The archived training log recorded cross-entropy and KL on a different final minibatch just before each checkpoint update. Here we evaluated the saved, post-update weights on identical batches at every age within each seed. Choosing and verifying use separate sets of 16 original batches drawn from the first 64 updates. Each role scores 65,536 next-token targets and 16,384 KL positions per model state. The two sets have disjoint token intervals and distinct exact windows. The packed source can share documents or near-duplicates across sets, and both sets were seen during fitting. [Training and checkpoint lineage](PROTOCOL.md#reconstruct-the-inputs-that-every-saved-checkpoint-has-seen)

| Seed | Top-four query | CE at 64 | CE at 128 | CE at 192 | CE at 256 | Change 256 − 64 and 95% paired-batch interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 731201 | Linear | 1.576794 | 1.537865 | 1.529435 | 1.523257 | −0.053537 [−0.058023, −0.049179] |
| 731201 | SiLU | 1.576916 | 1.537030 | 1.529666 | 1.523495 | −0.053421 [−0.057893, −0.049016] |
| 731211 | Linear | 1.594236 | 1.557215 | 1.548872 | 1.543852 | −0.050384 [−0.051767, −0.048982] |
| 731211 | SiLU | 1.594328 | 1.557089 | 1.548819 | 1.543631 | −0.050697 [−0.052225, −0.049167] |
| 731221 | Linear | 1.630587 | 1.603222 | 1.587511 | 1.583044 | −0.047543 [−0.050164, −0.044960] |
| 731221 | SiLU | 1.631874 | 1.603005 | 1.587861 | 1.582928 | −0.048946 [−0.051501, −0.046373] |

Absolute CE is in nats per token. Untouched Llama scored 2.052035, 2.073882 and 2.116568 in seed order. Every endpoint interval was below zero, with the same direction of decline at each age on the choosing batches. Intervals use 8,192 paired resamples of complete batches within each seed and describe sensitivity to the choice of probe batches. [Aggregate receipt, including both roles](fit-probe.safe.json)

## Domain differences and distance from untouched Llama

Math had the largest CE reduction in each fit, followed by wiki and code. The table averages the three seed-specific endpoint changes in the verification role. Wiki contributes half the scored tokens and most of the rise in overall forward KL. Code's KL fell in seeds 731201 and 731221 and rose in 731211. Math's KL rose in 731201 and fell in 731211 and 731221.

| Domain | Linear CE change | SiLU CE change | Linear forward KL change | SiLU forward KL change |
| --- | ---: | ---: | ---: | ---: |
| Wiki | −0.047676 | −0.047827 | +0.022247 | +0.022257 |
| Code | −0.038111 | −0.038230 | −0.001275 | −0.000858 |
| Math | −0.068489 | −0.070201 | −0.008147 | −0.006260 |

Across all scored domains, mean forward KL at ages 64, 128, 192 and 256 was **0.138331, 0.142895, 0.144404, 0.147099** for linear and **0.137717, 0.143308, 0.144072, 0.147066** for SiLU. This is KL from the untouched distribution to the adapter distribution, in nats per sampled position. It rose from 64 to 256 in every seed and arm. Within individual trajectories it could also fall between consecutive saved ages. [Domain and seed results](fit-probe.safe.json)

## What the equal-fit check established

For each seed the choosing role picked the same age in both arms. All three intervals on separate verification batches fell inside the registered equivalence band of ±0.010 nats per token. This establishes similar fit loss at the common age for these probes. The matched comparisons use the same training exposure as the ordinary update-128 comparisons.

| Seed | Linear / SiLU updates | Verification CE, linear − SiLU | 95% paired-batch interval |
| --- | ---: | ---: | ---: |
| 731201 | 128 / 128 | +0.000835 | [+0.000468, +0.001179] |
| 731211 | 128 / 128 | +0.000126 | [−0.000165, +0.000414] |
| 731221 | 128 / 128 | +0.000218 | [−0.000013, +0.000453] |

In the earlier archive, held PG-19 NLL moved in the opposite direction from training CE over updates 64 to 256. It rose from 2.60965 to 2.61203 for linear and from 2.60942 to 2.61205 for SiLU. Strict HotpotQA retrieval moved from 68.92% to 67.71% for linear and from 67.71% to 68.06% for SiLU. Fit CE alone would select the latest saved weights in all six trajectories. Held behavior varied by metric and arm, so an overall checkpoint decision requires its own validation criterion. The four saved ages delimit the observed training window, and this replay scored no new held answers. [Earlier held and operator trajectories](../../../docs/research/LIVE_TOKEN_OPERATOR_TRAJECTORY.md)

## HPG receipts

The CPU layout check was job `54109388` and the RTX PRO 6000 fidelity canary was `54109742`. Full runs completed as `54110215`, `54110216` and `54109743` for seeds 731201, 731211 and 731221, respectively. Workers checked the original weight bytes and required exact repeated loss vectors. A second reduction of the same authenticated safe receipts reproduced the aggregate byte for byte. Its SHA-256 is `856495c25458291a10b6934511e13423813e0300f689434ed7548ba468746afa`. [Aggregate receipt](fit-probe.safe.json) · [Replay instructions](README.md) · [Vector figure](../../../docs/demo/media/live-token-fit-probe.pdf)
