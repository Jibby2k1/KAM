# Which part of a prediction changes the next update?

**Partial replication.** We disturbed either the model's confidence in the right token or the way it divided the remaining probability among other tokens. When the two changes were equally large at every token, disturbing the alternatives caused more next-batch loss on average in both datasets. Dot attention passed the sign and uncertainty checks in both. One radial start reversed on news, so the joint transfer criterion failed.

![Results on two sources](positions.png)

## How to read the experiment

Imagine two models both put 60% on the correct word. One assigns the rest to a plausible synonym. The other spreads it over unrelated words. Their loss on this token is identical. Their training signals differ because each competing word contributes its own probability to the gradient. We exchange that conditional distribution between training paths while holding target confidence fixed. The other intervention exchanges only confidence.

At a frozen checkpoint we change the gradient signal, preserving the network Jacobian, optimizer history and proposed step length per parameter tensor. We apply AdamW to each signal and measure loss on the same next batch. Positive means that exchanging alternatives hurt more. The [earlier question](matched.md) compared two optimizer actions. The present question holds the action fixed. Both actions can get worse without changing which is preferable.

Suppose the maximum KL costs for two tokens are (3,1) for confidence and (1,3) for alternatives. Either swap can spend four units in total, but only one unit at each position can be matched. We give the batch control the same two units. For capacities x and y, twice the budget lost by matching per token equals the sum of absolute differences minus the absolute difference of the sums. The [Lean proof](Position.lean) also bounds a linear response to reallocation by the L1 change in allocation times the largest deviation of a sensitivity weight from a common center. [Axiom audit](Position.audit). This linear bound does not establish a neural loss bound.

## Results in millinats per predicted token

| Source | Attention | Per-token budget | Mean | Adjusted lower bound | Positive starts | Batch control mean |
|---|---|---|---:|---:|---:|---:|
| PubMed | Dot | Half | .02697 | .00724 | 9/9 | .08441 |
| PubMed | Dot | Full | .03807 | .00960 | 9/9 | .12609 |
| PubMed | Radial | Half | .02557 | .00664 | 9/9 | .07660 |
| PubMed | Radial | Full | .03609 | .00868 | 9/9 | .11410 |
| News | Dot | Half | .02251 | .00827 | 9/9 | .03338 |
| News | Dot | Full | .03278 | .01223 | 9/9 | .04338 |
| News | Radial | Half | .01972 | .00676 | 8/9 | .02139 |
| News | Radial | Full | .02841 | .01000 | 8/9 | .02295 |

All four primary comparisons per source needed positive lower bounds and positive effects for all nine starts. Lower bounds use 20,000 shared bootstrap draws of 12 four-probe time blocks with .05/4 lower tails per study. These bounds condition on the starts and article order. They cannot establish robustness across initializations. Batch controls are descriptive. The roughly 70% attenuation on PubMed did not recur consistently on news. Each source has its own feasible budgets.

## Why did one start reverse?

![Slope prediction versus measured change](directions.png)

For each news probe let w be the native AdamW endpoint, a and c the alternative and confidence endpoints, and L the next-batch loss. The first-order prediction is the inner product of the gradient of L at w with a − c. Subtract it from L(a) − L(c) to get the finite-step remainder. That remainder includes numerical error. The gradient uses the next batch for diagnosis only.

| Full per-token budget | Observed | Linear | Remainder | Randomized |
|---|---:|---:|---:|---:|
| Dot | .03278 | .03365 | −.00087 | .00009 |
| Radial | .02841 | .03054 | −.00213 | .00011 |

One shared random sign per parameter coordinate reflected both displacements around w, preserving lengths and mutual angle before rounding. Their mean loss gap was close to zero. This control also changes alignment with the network's internal structure. It does not isolate a specific circuit.

For radial start 15002 the local prediction was +.01022 and the measured change was −.00144. The remainder outweighed the local prediction. This decomposition locates the discrepancy but cannot identify a cause such as curvature or a particular article. The experiment shows a small one-step sensitivity. It establishes neither better pretraining nor a radial advantage.

## Scope and reproduction

Each study trained from scratch on 16,384 screened article prefixes of 151 tokens. Sources were [PubMed training shard 3](https://huggingface.co/datasets/ccdv/pubmed-summarization/tree/6b30a2cae59b11ed77cb19959bffccbbd18e1106/document) and [CNN/DailyMail training shard 0](https://huggingface.co/datasets/abisee/cnn_dailymail/tree/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/3.0.0). Exact article hashes and shared 32-token runs in screened prefixes were excluded across these streams. Near duplicates remain possible. The test concerns recurrence of a phenomenon in separate training runs. No checkpoint crossed datasets.

For each architecture and start, two paths shared 128 updates then diverged through update 512. We averaged the two recipient histories equally at 48 frozen probes. All native gradients replayed exactly. The maximum absolute native step replay discrepancy was below 0.000001 nats. Maximum relative KL matching error before float casting was below 0.0000005.

[PubMed plan](positions-pubmed-PLAN.md) · [News plan](positions-news-PLAN.md) · [PubMed intervention](positions-pubmed-jac.py) · [News intervention](positions-news-jac.py) · [PubMed training](positions-pubmed-science.py) · [News training](positions-news-science.py)

Run [positions.py](positions.py) with NumPy beside [positions.npz](positions.npz) to recover the tests. Run [positions_plot.py](positions_plot.py) with Matplotlib for the figures. These scripts reproduce aggregate results. The archive excludes text, weights and individual article predictions. The training excerpts show the procedure and require the original study inputs and module names.

The effects array contains loss changes from native in millinats. Axes are source, architecture, start, probe, recipient, intervention budget (per-token half and full then batch half and full), component (confidence then alternatives) and action (AdamW then scaled gradient). Budget records full mean feasible KL in nats. News geometry has axes architecture, start, probe, recipient, component and statistic (linear change, randomized linear change, randomized loss change in nats, original norm, randomized norm and rounding error norm).
