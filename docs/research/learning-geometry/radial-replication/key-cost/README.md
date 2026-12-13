# Which part of radial attention is the model using?

![Effects of targeted and rotated edits on loss and rank](effects.png)

On textbook prose we found evidence that the radial model uses a part of its score that a fixed query shift cannot reproduce on the same keys. That inference depends on the control. A rotation of the edit preserved its numerical values but often disturbed the attention distribution more. Matching the probability change reversed the mean loss contrast on all three panels. Only textbook prose then passed both criteria. This was a follow-up on previously examined data. The original decision remains negative.

Removing the term from the trained radial model raised loss compared with leaving it alone. That finding alone could reflect sensitivity to disrupting an already trained network. Inserting the analogous term into an already trained dot model also increased loss. The two architectures learned different parameters, so this intervention cannot establish how much of the difference between their original scores came from training.

## How much did removal hurt?

Positive entries mean removing the nonlinear term was worse than the stated alternative. Units are millinats per target. Brackets show adjusted 95% intervals for the matched comparison.

| Panel | Loss vs unchanged | Loss vs rotation | Loss vs matched rotation | Log rank vs matched rotation |
|---|---:|---:|---:|---:|
| Five text sources | +33.25 | −16.32 | +8.15 [2.44, 14.84] | −0.19 [−4.85, 3.65] |
| Municipal transcripts | +29.32 | −5.71 | +4.68 [−5.86, 19.28] | −0.49 [−9.77, 11.46] |
| Textbook prose | +30.70 | −3.78 | +14.11 [9.28, 19.08] | +6.17 [2.15, 10.25] |

For example, on textbooks the original radial loss was 5.17343 nats per token. Removing the term raised it to 5.20413. Rotation alone raised it further to 5.20790, but it spent 0.281 nats of local attention divergence against 0.167 for removal. After matching the two budgets, the rotated loss was 5.19002. This explains why the choice of control changes what we learn from the same removal.

For dot attention, inserting the term raised loss by 40.63, 87.98 and 40.04 millinats over unchanged predictions, respectively. It also raised loss by 20.96, 52.71 and 14.05 relative to matched rotation. Log rank worsened in each comparison. This rules against using the term as an immediate correction to these frozen heads.

## What the learned geometry looks like

We measured the distance of each key from a sphere fitted on development inputs. On textbooks, the median relative RMS deviation in squared distance was 18.9% for dot and 19.8% for radial in block one, then 20.4% and 19.0% in block two. The groups overlap. A picture of sphere fit alone cannot tell us which scores matter to predictions. The next figure uses 64-dimensional distances directly. Each of the nine starts contributes three heads per block, so the plotted points are correlated.

## A geometric question about one head

The radial head gives a key k the unscaled score q·k − ‖k‖²/2. A large key pays a cost even when it points the right way. Some of that cost is easy to reproduce in ordinary dot attention. Fit the cost by a constant plus a linear function of the key on development data. Let b be its slope, a its intercept and r the fitting error. Then

**q·k − ‖k‖²/2 = (q − b)·k − a − r(k)**

The constant −a disappears in softmax. The slope can be included in the query bias. The remaining term depends on squared distance from the fitted center b.

**r(k) = (‖k − b‖² − R²)/2**, where **R² = 2a + ‖b‖²**.

All keys on one sphere have the same residual, so one query shift suffices. Conversely, agreement up to a constant with a fixed query shift requires equal distances from that center. This statement assumes unchanged keys. A model can also learn a different key representation. [Try moving one key](https://www.raulv.dev/KAM/sphere.html) · [22 Lean statements on the sphere and changes of origin](sphere-proof/README.md)

![Distances from a sphere fitted on development keys, evaluated on textbook keys](geometry.png)

## What we changed

We froze 18 count-guided decoders after 2,048 updates, nine starts per rule, and fitted every head separately on 1,024 development windows by unregularized least squares with an intercept. No evaluation labels entered the fit. All designs had full column rank. In radial we added r back to the score before scaling, leaving the query-shift version. In dot we subtracted the residual calculated from its own keys. The output temperature, values and weights stayed fixed. Later layers saw the changed upstream states.

For a disruption control, cyclically move the edit by one position among the keys each query can see. This preserves its values but changes which key receives which edit. That may change attention much more or less. The second study therefore rescaled each rotated edit to the same forward KL as the targeted edit, separately for every query, head and layer. KL measures the change in the distribution of attention, in nats. In the second block each branch measures change from the unedited score at its own input. Matching this scalar cannot match the change in the values read out or the final prediction.

For a nonconstant edit, forward KL increases continuously from zero without bound as the positive scale grows. A unique scale therefore matches each positive target in exact arithmetic. Constant edits always have zero cost. [Derivation and 16 Lean statements](proof/README.md)

## Evidence and limits

We reused the same previously evaluated [text and meeting panels](../ranking/README.md) and [textbook windows](../textbooks/README.md). The five text sources, three governments and seven textbooks have equal weights within their respective panels. We used paired resampling over starts and either 32-window text blocks, shared calendar months or chapters within books. Each study used 180,000 draws and Bonferroni adjustment across its 24 contrasts. A claim about direction required both loss and log rank to pass against both native and rotated attention in all three panels with at least eight favorable starts per comparison. The matched study is a sensitivity check.

Model code expects the original frozen weights, token arrays, development traces and reference archives. Public results include aggregate scores and scripts. The formal proofs concern finite real arithmetic. Device checks and score replays are separate empirical checks.

[Original protocol](original/PLAN.md) · [Original scores](original/scores.csv) · [Matched protocol](PLAN.md) · [Matched scores](scores.csv) · [Both sets of comparisons](controls.csv) · [Head geometry](geometry.csv)

### Numerical checks and accounting

All native outcomes replayed. In the matched run the unrotated outputs, single-layer results, coefficients and traces matched the first study exactly. The maximum absolute forward KL discrepancy across tested rows was 3.52 × 10⁻⁷ nats or less. Mean aligned and matched costs agreed to eight decimal places in all six model–panel pairs. Average matched KL for radial was 0.209, 0.170 and 0.167 nats, versus 0.321, 0.252 and 0.261 for dot. An independent script reproduced 60 summaries and 48 decision checks.

The successful studies consumed 218 and 320 L4 seconds. A setup failure used 23 additional seconds. Three jobs in the first matching attempt exceeded the registered tolerance, so we excluded the entire attempt (261 seconds) and reran all fits using [centered arithmetic](NUMERICS.md). The tolerance and analysis were unchanged.
