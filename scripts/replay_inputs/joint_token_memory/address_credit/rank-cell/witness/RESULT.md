# How far can the query move before all correct values are lost?

The nearest shortlist boundary can remove an irrelevant address and leave the answer accessible. We verified a separate lower bound for the distance to losing every correct value, then measured it on the same [frozen native query sample](../RESULT.md). All three paired seeds share the 32 host groups and 16 positions per host. The experiment uses the original causal key bank, 16 recent and eight distant slots, and five checkpoints through 8.39 million supervised training targets.

## From one correct witness to a certified radius

Choose a key that carries the correct value. For each wrong key, divide its score gap from that witness by the norm of their key difference. This is the minimum query displacement needed for that wrong key to reach the witness. Give already competitive keys and identical wrong-key vectors distance zero. To lose every correct value from a top-(k) list, at least (k) wrong keys must reach the witness. The (k)th smallest wrong-key distance therefore gives an open radius within which at least one correct value is still selected. Use the strongest bound over all correct witnesses. [Lean proof](../KamWitnessRadius.lean)

Pairwise worst directions may differ, so this is a lower bound. A perturbation that actually removes every correct value gives an upper bound. We tested three directed moves and three isotropic directions over the same distance grid, then refined a verified failure along each ray. A ray search can miss other directions or narrower failure intervals.

## Measured separation

| Final checkpoint | Recent certified value radius / list radius, median | Distant certified value radius / list radius, median | Comparable distant queries |
| --- | ---: | ---: | ---: |
| Correct address labels | 19.96× | 10.31× | 225 |
| Dot | 14.61× | 7.65× | 140 |
| Age-shifted labels | 14.33× | 7.07× | 126 |

These ratios are descriptive within each model's initially correct queries, excluding exact boundary ties and degenerate radii. In the final correct-label distant cohort, targeted rays find a failure endpoint for all **225** comparable queries, and random rays find one for **202**. The median targeted endpoint is **1.45×** the certificate, giving a scale for how conservative the bound is on this searched cohort. On the 202 cases both searches cover, the median targeted endpoint is **0.194×** the random endpoint. Every audited move at 99% of a positive certificate in the independent check direction kept support.

Comparing models on jointly successful positions answers a narrower paired question. Correct labels increase the mean recent certificate over dot by **0.04020 [0.02026, 0.06479]** normalized-query units across 195 paired positions and seeds. The mean distant difference is **0.02720 [−0.01061, 0.06329]** over 71 such pairs. Intervals resample hosts and training seeds. The evidence for stronger recent robustness is clearer on this conditioned sample. The theorem and these measurements concern fixed keys and query embeddings. The ground-truth value is supplied to the diagnostic.

## A virtual witness can give a stronger certificate

A candidate that beats two correct keys also beats any convex combination of them. The mixture can act as a witness even when the bank never stores it. For example, place two unit correct keys at ±30° and two wrong keys at ±75°, with the unit query pointing right and top-one selection. The best actual-witness certificate is 0.383 and their midpoint certifies 0.532. The infimum distance to a wrong winner is 0.793, the distance to the bisector at 52.5°. [Verified mixture lemma](KamVirtualWitness.lean) · [Axiom audit](KamVirtualWitness.audit)

The [measured two-key mixture experiment](MIXTURE_RESULT.md) finds larger certificates on some held queries, with zero median gain in every arm.

## Evidence archive

HiPerGator CPU array 54420108 completed all nine shards. The public [procedure](PROTOCOL.md) and [aggregate summary](summary.json) give the counts, paired intervals, and quantiles across all arms and checkpoints. The [plot script](plot.py) reproduces the figure from this summary. Per-query experiment records are preserved in the research archive.
