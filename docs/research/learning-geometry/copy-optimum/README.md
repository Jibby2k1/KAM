# When a better reliability estimate costs more bits

On [Brown](../brown-copy/README.md), a simple gate that learned how much to copy without seeing the decoder's confidence beat a formula using estimated reliability on all four neural point estimates. The formula won with two count baselines. These are exploratory comparisons on previously inspected data. We retain the simpler neural control. There is no evidence here that radial attention beats dot attention.

## What the math says

Suppose all previous occurrences of a four-byte context agree on the next byte. Let b be its base probability, r the conditional chance the vote is correct and m the fraction copied. Its new probability is x = b + m(1 − b). Every other byte keeps its relative share of the remaining mass. Up to a constant the expected log score is

    L(x) = r log x + (1 − r) log(1 − x)
    L′(x) = (r − x) / [x(1 − x)].

The best feasible x is max(b, r). Thus m = max(0, (r − b)/(1 − b)). For a 60% reliable vote and a 20% base probability, copy half. If the base already gives it 80%, copy zero. The [Lean proof](CopyOptimum.lean) uses a tangent bound for 0 < b < 1, 0 ≤ r < 1 and 0 ≤ m < 1. The case r = 1 is a limit. The [audit](CopyOptimum.audit) covers four statements. Nothing in the proof guarantees we can estimate r accurately.

## What happened with estimated reliability

We froze the prior Brown decoders. W uses original merges and F uses free merges. We fit separate models on unanimous FineWeb and C4 calibration cases for each encoding. The direct gate learns a logistic weight by optimizing the mixture log score. The reliability estimator instead fits logistic hit probability by binary cross entropy, then applies the formula. Both use standardized inputs, 256 Adam steps at 0.03, ridge coefficient 0.001 and initial intercept log(3/7). The 94 visible features omit base confidence. The 96 include vote probability and its log. Even a direct gate with 94 features still mixes with the base distribution.

Positive numbers favor the 96-feature reliability rule. Log savings are millibits per **all 257,073 target bytes**, with no change outside unanimous votes. Brier reduction is the decrease in mean squared binary error per unanimous vote, multiplied by 1,000, versus direct 94. There are 20,408 unanimous votes for W and 11,867 for F. Their respective hit rates are 54.60% and 37.42%. Compare methods within rows.

| Decoder | vs direct 96 | vs direct 94 [95%] | Brier reduction |
|---|---:|---:|---:|
| W dot | +0.444 | −0.260 [−0.580, +0.039] | 3.262 |
| W radial | +0.478 | −0.203 [−0.524, +0.097] | 3.418 |
| F dot | +0.197 | −0.293 [−0.429, −0.159] | 1.154 |
| F radial | +0.197 | −0.291 [−0.428, −0.155] | 1.207 |
| W Witten–Bell | +0.799 | +0.698 [+0.438, +0.951] | 3.912 |
| F Witten–Bell | +0.310 | +0.358 [+0.189, +0.528] | 3.795 |

The rule needed positive lower bounds against both direct gates in every neural cell. It failed. Withholding confidence from the hit estimator also lost to direct 94 in every cell. Intervals are nominal paired 95% percentiles from resampling 500 files 16,000 times (PCG64 88140), conditional on three neural fits or one count model. Deleting any one of 15 genres preserves each net sign. Individual genres differ. No fresh confirmation or adjustment for exploratory selection.

![Score decomposition](../../../demo/spectrum.png)

For the realized binary outcome let h and x denote the probabilities assigned by the direct and formula forecasts. Log savings integrate 1/(t ln 2) from h to x. Brier savings integrate 2(1 − t). Split either integral at fixed boundaries by clipping both endpoints to each band. Changes near zero carry much more weight under log scoring. For W dot, the portion below 1% costs 0.744 millibits per byte even though only 0.69% of unanimous seed-events have changes in that band. For F dot, 1–5% costs 0.399. These bands partition changes, not examples. The cut points were chosen after seeing the two metrics disagree. For F dot, almost the entire loss occurs when the formula increases the vote probability. Simply reverting to the base when its probability exceeds estimated reliability accounts for only −0.002 relative to direct 94 on those cases.

## A separate test on all repeat events

Removing confidence from the direct gate and refitting on all eligible repeats saved W dot 1.231, W radial 1.222, F dot 0.704 and F radial 0.705 millibits per overall byte. The 95% intervals all exclude zero. For W dot, shared positions contributed +2.345 while exclusive positions cost 1.114. The corresponding net count gains were +0.640 and +0.087, with the latter unresolved.

![Optimal copy weight and all-repeat ablation](../../../demo/calibration.png)

Across 14,020 shared offsets, swapping just the two confidence inputs and averaging over both learned maps and base distributions favored F by 0.674 for dot and 0.645 for radial. The learned maps contributed 1.880 and 1.912. Restricting to overlapping central calibration ranges reduced map contributions to 0.290 and 0.329. Refitting on 45,759 matched calibration offsets and averaging across both calibration objectives reversed the input comparison to −0.854 and −0.809. The apparent advantage depends on the calibration population. These interventions do not establish a causal hidden representation advantage.

[Aggregate scores](rule.json) · [Band contributions](spectrum.json) · [All-repeat results](whole.json) · [Aggregate checks](check.py)
