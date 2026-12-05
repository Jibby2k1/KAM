# Learning whom to trust when reliability is hidden

The signed-product gate learned to use a source's audit history when its reliability was hidden or disputed. Across five paired seeds on unseen hazard–audit combinations, its excess loss over the exact observable-data oracle was **0.00955 nats per prediction**, compared with **0.01523** for the parameter-matched GRU. The improvement of **0.00568 [0.00374, 0.00762]** exceeded the registered 0.005 mean threshold, with positive signs in all five seeds. The fixed-seed held-history interval is **[0.00523, 0.00614]**. Both readers have **474** trainable parameters and see the same evidence by the time they forecast. [Registered design](PROTOCOL.md) · [Learning and trust figure](../../../docs/demo/media/hidden-source-trust.png)

| Held stratum | Predictions | Signed gate regret | GRU regret | Paired improvement, nats |
| --- | ---: | ---: | ---: | ---: |
| All crossed histories | 62,208 | 0.00955 | 0.01523 | 0.00568 [0.00374, 0.00762] |
| Neutral badge | 20,622 | 0.01097 | 0.01772 | 0.00675 [0.00435, 0.00915] |
| Audits dispute the badge | 5,944 | 0.02130 | 0.03127 | 0.00996 [0.00443, 0.01550] |
| First correct report after a real state change | 4,387 | 0.01037 | 0.01580 | 0.00543 [0.00214, 0.00872] |
| Joint shift in reliability, revision rate, audit rate and length | 124,416 | 0.03421 | 0.04534 | 0.01112 [0.00714, 0.01511] |

Each prediction is a binary next-state forecast. The oracle tracks the joint distribution over the latent fact and both persistent source types. It knows the data-generating rule and sees the identical observable sequence. The learners train on sampled next-state labels and never see the oracle or hidden source types. The badge is an informative prior, with the latent type drawn separately each episode. The signed gate beats the static badge filter on full crossed histories, whose regret is **0.01569**. The shifted role changes several dimensions together, so its gain does not attribute the effect to one shift. Disputed, neutral-badge and correction strata overlap and are secondary.

## Which part of the forecast changes?

In 1,024 independent held histories, we changed one audit from failure to success while keeping the contradictory report, earlier history and all other inputs identical. The oracle's immediate forecast moved **4.49 percentage points** toward the report. The signed gate moved **4.34** points at update 384 and **8.19 [7.65, 8.72]** points at the final checkpoint. The GRU's final movement was **1.03 [0.42, 1.64]** points. Meanwhile the signed gate's overall mean absolute distance to the oracle's marginal reliability fell from **0.2272 to 0.0551**. Rising overall agreement can coexist with an overshoot on a specific intervention.

Replacing just the selected source's trust weight with its successful-audit counterpart at the frozen read site recovered the full immediate effect. The inverse swap removed it. Replacing the unused source's weight left the forecast exactly unchanged, which checks the read site's wiring. The lower-right panel traces one predetermined held example, the first eligible paired example with a positive badge. The full aggregate averages across all examples and fitted seeds.

A single signed weight can miss a feature of the exact filter. If a source's conditional accuracy is $a_0$ when the fact is zero and $a_1$ when it is one, the opposing report likelihood ratios are $a_1/(1-a_0)$ and $(1-a_1)/a_0$. Above chance, these ratios are reciprocal exactly when the two conditional accuracies are equal. The signed-product gate imposes reciprocal updates at a fixed fact prior. On crossed histories, the omitted even log-odds term exceeds 0.01 on **60.5%** of predictions and **72.7%** of disputed predictions. Moreover, exact audit conditioning moves the fact prior by more than one probability point before the report on **11.8%** of crossed predictions. This verifies a limitation of the local factorization. It does not assign the learned model's overshoot to a single cause. The gate can compensate using its learned history. [Lean identity and representational condition](CoupledTrust.lean) · [Exact coupling diagnostics](coupling.safe.json)

The same frozen predictors face a [further held test with inaccurate audits](verification_shift/RESULT.md). The advantage reverses when the audit channel carries no information.

## Reproduction

HPG fixture **54318184**, fit array **54318185**, and held array **54318186** completed on UF DSI L4 GPUs with exit 0:0. No Bala GPUs were used. Each fit sees **1,474,560** labels at the same optimizer schedule and matched initial weights. The independent local CPU replay matches the held panel hashes and the statistical decision, with all final paired gaps within **0.000008 nats** across seeds and strata. [Source hashes](SOURCE.sha256) · [CPU replay](cpu-summary.safe.json) · [Checked archive](rows.safe.json.gz) · [Lean audit](lean-verification.txt)

Replay the archived results with `python -B report.py rows.safe.json.gz summary.safe.json`, then run `python -B plot.py summary.safe.json hidden-source-trust.png`. To fit from scratch, run `python -BWerror run.py fixture <checkpoint-root> 661337 --cpu`. With the same root, pass `fit` and then `held` for each seed in `source.py`. Omit `--cpu` on the pinned CUDA worker. The held script verifies each checkpoint's hash before use. Run `python -BWerror coupling.py coupling.safe.json` to check the reconstruction and the scope of the signed update.
