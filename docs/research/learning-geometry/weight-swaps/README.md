# When does swapping a learned component tell us what it does?

A temporary spline left a measurable trace after we removed it. On Reuters, its query and key weights worked better with their original partners than with weights trained using a linear branch. But those swaps also moved the predictions farther. When we controlled how much predictions moved, we found little evidence that this pair was unusually sensitive.

![Three ways to compare transplant penalties on Reuters](movement.png)

## Learn with a branch, then remove it

We trained two small decoders from each of three starts on four passes through the same 4,096 windows. Both branches learn 192 amplitudes and 192 input angles. The spline takes absolute values of projected query coordinates and the linear variant keeps their signs. After 256 updates we switched the branches off. Both models spent the next 256 updates using ordinary dot attention. Adam kept its history for shared parameters. A third model used plain dot throughout.

| Temporary spline savings in millinats per target | vs plain dot | vs temporary linear |
|---|---:|---:|
| Europe PMC abstracts | −0.132 | −0.313 |
| Kubernetes | −0.887 | −0.945 |
| Reuters | +0.701 | +0.411 |
| BillSum | −0.102 | −0.204 |
| Equal-source average | −0.105 [−0.305, +0.087] | −0.263 [−0.467, −0.059] |

On 207,000 targets per start, the temporary spline missed the required one-millinat savings against both controls. It also cost 0.766 [0.323, 1.276] against training with the spline for all 512 updates and disabling it only at inference. [Per-start losses](training.csv). We verified identical orders and plain-dot outputs after removal, including all three spline histories through step 256 against the archived runs. Two workers originally failed to locate a reference file at the halfway audit. Both were rerun with the corrected path.

## Why a transplant can mislead

Exchange query and key weights and biases in both blocks. Keep everything else in each recipient. On Reuters, using spline-trained queries and keys instead of linear-trained ones saved 0.560 millinats with the spline-trained remainder but cost 0.226 with the linear-trained remainder. All three starts changed sign. Adding the two costs of breaking up the original pairs gives 0.786. This measures a dependence on which weights are combined. Many different training changes might cause it.

For a fixed prefix, let p be the original forecast, q the edited forecast, d the change in logits and y the actual token. The increase in log loss is exactly

    log p(y) − log q(y) = KL(p ‖ q) + Σᵢ p(i) d(i) − d(y).

The first term measures how far predictions moved in the direction from p to q. The remaining terms ask whether the true token received a larger logit boost than the original forecast expected. They average to zero if the answer is drawn from p. They need not average to zero on real text.

For example, if p is (0.5, 0.5) and q is (0.6, 0.4), the movement is 0.0204 nats whichever token appears. The loss change is −0.1823 for the first token and +0.2231 for the second. A large transplant penalty can arise even when the original forecast is correct in distribution.

[Lean identities](Movement.lean) · [Axiom audit](Movement.log). The decomposition assumes normalized p and the log-probability change implied by a common normalizer. The proof is pointwise. It does not assume measured tokens came from p.

## Two controls for movement

**Match on training text.** For each start we used the first 16 training windows to measure the six directed swaps. Interpolating each set of query and key parameters toward its donor matched the smallest full-swap KL within 0.05%. Different directions required different fractions. The resulting costs are sums of two partial edits. In Reuters, movement still varied from 0.179 to 0.233 millinats across pairs. The spline–linear cost was 0.235 [0.143, 0.362]. Its excess over linear–dot was 0.005 [−0.103, 0.198] and over spline–dot was 0.004 [−0.058, 0.098]. The residual was 0.042 [−0.019, 0.096]. The primary test for extra sensitivity failed.

**Match at each prefix.** For each pair add the KLs of the two full edits to obtain K. Take the smallest K among the three pairs as m. Make both edits with probability m/K and otherwise leave both models intact. A pair with K = 0 stays intact. This exploratory control matches expected movement exactly using only the forecasts. We average the two possible losses analytically. Averaging probabilities before scoring would answer a different question.

On Reuters the shared expected movement was 0.166 millinats. Total costs were 0.191 for spline–linear, 0.173 for linear–dot and 0.188 for spline–dot. The first excess over linear–dot was borderline. Its lower bound shifted from +0.000034 to −0.000164 when we repeated the calculation with 200,000 independent bootstrap draws. The difference from spline–dot included zero. On Kubernetes the spline–linear cost was 0.011 [−0.046, 0.045] at movement 0.070. The residual offset most of the movement.

The first version of this check wrongly required positive movement everywhere. With one visible key the attention weight must be one. Changing only queries and keys then does nothing. We required exactly zero there and checked all other positions. [Single-key proof](Singleton.lean) · [Audit](Singleton.log) · [Equalization proof](Equalize.lean) · [Audit](Equalize.log).

## Scope and checks

All panels were previously examined. The swaps use 512 Reuters and 100 Kubernetes windows with 150 targets each. We checked intact and full-swap losses against earlier results where available, replayed the decomposition independently and verified restoration and same-state swaps. Three starts and possible dependence across windows limit precision. The training comparison used 20,000 paired draws over starts and journals, code components or windows with three adjusted comparisons. The swap analysis used paired starts and Reuters windows or Kubernetes components and adjusted eight tests within each analysis. The exploratory control reuses the primary draws. No fresh-source or general architecture advantage follows.

In the data files A means temporary linear, I temporary spline and D plain dot. The first letter of a directed calibration row denotes the recipient. Scores for swaps are summed in both directions, in millinats. Calibration KL and training losses are in nats.

[Training calibration](calibration.csv) · [Swap scores](scores.csv) · [Adjusted contrasts](tests.csv) · [Expected costs](coin_scores.csv) · [Exploratory contrasts](coin_tests.csv) · [Sensitivity](sensitivity.log) · [Figure script](plot.py)
