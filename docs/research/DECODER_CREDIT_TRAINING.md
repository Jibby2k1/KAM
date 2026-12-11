# Which examples should teach the decoder?

In ordinary memory training, the memory branch can supply the right answer before a randomly initialized decoder knows how to predict it. The resulting loss gives the decoder very little gradient on those examples. Adding a targeted minimum contribution per example improves both the active predictor and the same decoder with memory disabled. Giving essentially the same amount of extra credit uniformly or in reversed order helps less. [Earlier gradient measurement](COLD_CLASS_TRANSFER.md)

![Binary curvature mechanism and the matched endpoint effects for three credit policies](../demo/decoder-credit-training.png)

## The intervention

The emitted target probability is $q=ap+m$, where $p$ is the native decoder's contribution before mixing, $a$ is its effective share, and $m$ is the pure memory mass. The decoder's ordinary logit gradient is its standalone gradient multiplied by $r=ap/q$. The floor raises this multiplier to at least 0.5 by adding a detached multiple of the native-only derivative. In the exact forward pass it adds zero, so all policies report the same ordinary likelihood at the same model weights. It leaves the direct memory-branch derivative unchanged in the matched fixture. Uniform and reverse controls redistribute the same extra credit at their current weights. [Threshold and floor identities](CreditThreshold.lean)

Holding memory fixed, differentiating the native update gives $rH-r(1-r)gg^\mathsf{T}$ for ordinary training, where $g$ and $H$ are the native gradient and Hessian. The negative term can dominate when the decoder assigns low probability to a target memory can already predict. In the active floor region, recomputing the update field gives the derivative $0.5H$. A binary fixture verifies ordinary curvature by differentiation and the recomputed floor field by finite differences. The rightmost part of the mathematical plot leaves the floor inactive. This local calculation describes fixed memory and does not establish global convergence. [Binary curvature identity](UnaryCurvature.lean)

## Matched cold-start results

All 15 cells pair the same random initializations, sampler, optimizer schedule and target exposure. The four memory arms use the same transferred class weights and a frozen 0.2 memory mixture. The local-only baseline is trained separately. The full endpoint has 170,333 targets across 256 development hosts.

| Training policy | Active perplexity | Decoder-only perplexity | Active gain over ordinary | Decoder-only gain over ordinary |
|---|---:|---:|---:|---:|
| Ordinary memory likelihood | 31.9545 | 43.9377 | | |
| Targeted floor | 29.3449 | 39.0312 | +85.194 [82.883, 87.577] | +118.410 [115.249, 121.657] |
| Uniform extra credit | 30.5434 | 41.4604 | +45.167 [43.681, 46.643] | +58.035 [55.796, 60.240] |
| Reversed extra credit | 30.7158 | 41.8036 | +39.536 [38.149, 40.937] | +49.790 [47.885, 51.691] |
| Local-only training | 37.7474 | 37.7474 | | |

Gains are millinats per ordinary target. Paired 95% intervals resample hosts with three fixed seeds. All three added-credit policies clear the active and decoder-only development comparisons against ordinary memory training. The floor also clears the specificity comparisons against both controls in every seed. It improves the active prediction over uniform by **+40.027 [38.434, 41.640]** and reversed credit by **+45.658 [43.927, 47.392]**. It improves the decoder-only replay over both by **+60.375 [58.237, 62.583]** and **+68.620 [66.232, 71.020]**. [Full aggregate and traces](DECODER_CREDIT_TRAINING_RESULTS.json)

The targeted arm adds 5.28 percentage points of native responsibility per target on average across the run. Uniform and reversal add 5.42 and 5.44. The floor's stronger result occurs with slightly less total added credit on its actual training trajectory. On development, targets without positive suffix support contribute +72.741 of the +85.194 active gain. This locates most of the gain outside direct memory hits. The floor closes about 78% of the decoder-only log-loss gap to a separately trained local decoder. The local-only model still has better standalone perplexity.

![Paired training trajectories on the same 32 windows and the average credit assigned through training](../demo/decoder-credit-trajectories.png)

All 15 training tasks in job 55232758 and the independent checksum audit 55232939 completed. The two newly run ordinary baselines reproduce the previous active baseline scores to numerical precision. Every model saw 16,776,960 labeled bytes. The registered endpoint selects the targeted floor for independent publisher transfer. [Checkpoint and exposure audit](DECODER_CREDIT_EXPOSURE.json)

The selected floor also improves both prediction modes and beats both credit controls on the frozen court panel. [Independent court results and source qualification](DECODER_CREDIT_TRANSFER.md)
