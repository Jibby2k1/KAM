# A larger radial write has a small downstream effect in the held decoder

The first-block comparison clears the prespecified geometry and physical checks in all three paired checkpoint seeds. On 128 fresh generated mirrored bitemporal families, the native radial write improves the payload margin by **0.00318 [0.00048, 0.00715] logits** over the same-key forward-KL dot refit and **0.00179 [−0.00135, 0.00592] logits** over the matched sham. Both upper bounds are below the registered +0.10-logit practical effect. The first contrast is small and positive. The sham contrast is compatible with zero. This is an exclusion at the selected sites and task, with conditioning on three audited fixed checkpoint pairs.

## Frozen test

The earlier all-head audit selected the sites using only 32 commissioning families and no answer labels. This fixed block zero and selected heads zero, one and two for training seeds 791513, 791543 and 791553. The held role uses 128 other families, each with two assignment worlds. It shares neither role with the earlier site selection or assessment. A held family qualifies per seed only when both worlds pass a forward-KL floor of 0.001 nats, a realized post-OV write movement of at least 1% of commissioning stock RMS, and the norm and orthogonality checks for the matched sham. Both worlds retain the native mask and all off-site head probabilities at the intervention.

The physical checks include bitwise stock and native probability-clone parity, lifted parity, the affine-payload null control, and independent checking of the realized sham dose. Maximum native-versus-lifted error over all 192 task logits is \(5.73\times10^{-6}\) in both architecture groups. The sham starts from the same issued refit recipient and uses a matched-norm direction approximately orthogonal to the actual post-OV restoration. Cases without a valid matched sham remain outside that seed's conditional estimate. The pooled all-roster comparison includes the registered refit fallback. [Prospective source, controls and decision](PROSPECTIVE_E703.md)

## Confirmatory results

All displayed margins use the target logit minus the maximum of every other original payload logit. Effects first average the two worlds, then average admitted families separately for each seed and give the three seed estimates equal weight. Intervals share 20,000 whole-family bootstrap draws across arms and seeds with separate admitted denominators. The Bonferroni intervals have joint nominal 95% coverage over the two effects for these fixed checkpoints. Every admitted denominator stays positive in every draw.

| Training seed | Both worlds qualify out of 128 | Native minus dot refit | Native minus sham |
| --- | ---: | ---: | ---: |
| 791513 | 96 | +0.00446 | −0.00047 |
| 791543 | 87 | +0.00010 | −0.00019 |
| 791553 | 58 | +0.00496 | +0.00605 |
| Equal seed average | 22 common to all seeds | **+0.00318 [0.00048, 0.00715]** | **+0.00179 [−0.00135, 0.00592]** |

The prespecified floor was 48 qualifying families in each seed. Another 103 families qualify in one or two seeds and three in none. On the full roster, descriptive contrasts are +0.00287 logits versus the refit and +0.00143 versus the sham.

Native radial joint strict counts are 127, 84 and 104 out of 128. The corresponding separately trained dot counts are 122, 116 and 111. Within the seed-specific eligible subsets, radial native counts are 95/96, 58/87 and 49/58. All five arms give the same counts in each model and subset with one exception. Dropping key energy reduces seed 791553 radial strict joint and full-payload accuracy by one family in both scopes. All counts require success in both assignment worlds. The native, sham and refit comparisons share the same reader and inputs. The independently trained dot models provide a separate skill reference. [All-arm pooled statistics and scope checks](assessment.safe.json)

## Interpretation

The earlier final-block intervention had no qualifying geometry. Larger write movement now makes the causal contrast estimable, yet changing this native radial write yields a much smaller payload-margin effect than the practical floor. A dose-matched sham controls for disturbance magnitude. A separate positive control directed toward an independently verified answer-changing write at the same site and of the same dose would test how responsive the frozen suffix can be under the intervention. A same-key query fitted directly to the native write answers a different question about which functions remain attainable after changing the scoring family.

## HiPerGator receipts

One Joel RTX PRO 6000 ran commissioning job 53976567 and held job 53976817. Source-local CPU job 53977074 verified the worker, rederived owner labels, and scored the pooled outcomes. The public aggregate leaves input rows, targets and logits on HiPerGator. The original pooled output SHA-256 is 82895aa8f694bf088ad49723092d7ff20187962c47c35e94123150a03f78426f. The physical seal SHA-256 is e9d3e10cecbc5dd5de67e7014db70fa306253a300baaf44932e9155175104c0f.
