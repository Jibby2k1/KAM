# A costly swap can still point downhill

The [original swap study](../attention-swap/README.md) found that changing the scoring rule in both layers raised log loss for both decoders on manuals and research projects. Two follow-ups narrow that finding. **On projects, moving slightly toward the other rule reduced loss locally. On books, the evidence that the dot model preferred its own rule was inconclusive.** Neither test establishes a predictive advantage from training with radial attention.

![Initial slopes on manuals and projects and full swap costs on books and abstracts](rule-transfer.png)

## How far did we move?

A dot head scores a key by its alignment with the query. Radial attention subtracts half the squared key length before scaling. Let λ be the fraction of that penalty applied. For a 64-dimensional head the score is

    score = (q · k − λ ‖k‖² / 2) / 8.

We froze the weights and moved every head together. At distance u from the trained rule, λ = u for dot and λ = 1 − u for radial. At u = 0 both models use their own rules. At u = ½ both use the same scoring formula with different trained weights. At u = 1 each uses the other's rule.

The slope is the derivative of mean negative log likelihood at u = 0. For instance, on projects the dot model’s slope predicts a saving of about 0.054 millinats per target for a 0.01 move under a first-order approximation. That calculation does not measure a finite gain. At the measured halfway point the mean cost had already turned positive.

| Opened source | Training rule | Initial slope [adjusted interval] | Halfway cost | Full swap cost |
|---|---|---:|---:|---:|
| Manuals | Dot | 0.29 [−12.82, 11.48] | 4.14 | 12.20 |
| Manuals | Radial | 4.24 [−2.08, 10.81] | 9.08 | 31.90 |
| Projects | Dot | −5.41 [−9.83, −1.22] | 1.42 | 9.96 |
| Projects | Radial | −4.28 [−7.87, −0.62] | 1.36 | 16.34 |

Costs are changes from native loss in millinats per target. Slopes use the same units per unit of u. Both project slopes agreed in sign with central differences at ±1/256. No self-weight clamp landed exactly on the boundary at the native point, though finite steps crossed some boundaries. Neither manual slope resolved. The midpoint failed to beat both endpoints in every comparison at update 128. These data do not identify the best penalty strength.

## Does the preference extend to other genres?

The second study repeated the full swap on two other previously examined panels. Positive costs favor the trained rule. The interaction adds the two swap costs, so a positive sum can coexist with an uncertain individual preference.

| Opened source | Native dot / radial perplexity | Dot to radial | Radial to dot | Interaction |
|---|---:|---:|---:|---:|
| Books | 842.48 / 844.09 | 2.12 [−2.29, 6.46] | 7.84 [1.95, 19.42] | 9.96 [2.30, 24.12] |
| Research abstracts | 283.95 / 282.99 | 13.86 [9.11, 18.36] | 17.93 [11.22, 31.35] | 31.79 [22.32, 46.49] |

The joint claim required both individual costs and their sum to be positive on both sources. Five of six comparisons passed. The dot result on books left **log-loss transfer unresolved**. Mean log rank passed its separate test and top-one accuracy did not. Native perplexities are descriptive. The interventions reveal what each trained network relies on, leaving the choice of training rule open.

## What was held fixed?

Both studies replayed the same 48 training trajectories, six initializations crossed with four data orders per scoring rule. The width-192 decoder uses two layers of three heads, each attending to at most three positions. All four panels had been examined before. Each contains 256 works with 150 next-token targets per work. Checkpoints at updates 33, 64, 96 and 128 reuse fits and documents. Update 128 is primary. Native predictions reproduced the archived scores. In the external full swap study, restoring the original rule reproduced native measurements in all 192 fit-checkpoint pairs.

Approximate paired 95% bootstrap intervals use 100,000 draws, resampling starts and orders separately and keeping models paired. The slope study resampled 256 manual families or 133 project calls. The external study resampled 256 book surname groups or 16 journal-month groups within six journals, retaining all works in each sampled group. Few training starts and shared journals limit precision. Bonferroni adjustment covers 160 tests in the slope study and 324 in the external study separately. Each supported sign also requires agreement in at least five of six start averages and all four order averages. Neither study supplies a blind replication on new training runs.

The CSVs use nats, natural log rank and top-one proportions. The sign of accuracy contrasts is reversed so positive cost always means worse performance. In the external tables, articles are research abstracts and did is the sum of swap costs.

[Slope scores](tangent-scores.csv) · [Slope tests](tangent-tests.csv) · [Derivative checks](finite.csv) · [External scores](external-scores.csv) · [External tests](external-tests.csv) · [Figure source](figure.py)
