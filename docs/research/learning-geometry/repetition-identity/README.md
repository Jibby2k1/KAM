# Can an apparent repetition benefit arise without a response to repetition?

**Yes.** Two loss tables can give identical recurring-work, held-work and difference scores even when only one responds to the second block. Measuring every path on both adaptation panels allows us to separate two contributions to the reported difference.

[Lean proofs](Exposure.lean) · [Compiler and axiom audit](audit.log) · [Reproduction](proof.sh)

## The experiment as a table

Fix a training fit, adaptation split, learner and starting rule. The first and second adaptation blocks each present either A or B. AA repeats A, while BA presents B and then A. Let L(BA,A) denote the final average cost on the works in A. H is a separate held panel. Lower costs are better. All examples below are constructed numbers.

The following scores compare different versus repeated blocks, holding the last block fixed within each subtraction.

    R = [L(BA,A) − L(AA,A) + L(AB,B) − L(BB,B)] / 2
    U = [L(BA,H) − L(AA,H) + L(AB,H) − L(BB,H)] / 2
    D = R − U

R measures the advantage on the final block's works of having also seen them earlier. U measures the advantage of repeated coverage on H. A positive D means the first advantage exceeds the second. It does not require either advantage to be positive. D here denotes the exposure contrast, unrelated to a score-space Fisher residual.

## A counterexample with no dependence on the second block

Consider two tables of losses. The first decoder retains a benefit on whichever works appeared in the first block. Its second block has no effect. The second decoder performs better on both training panels whenever the blocks match. Both assign cost 2 on H for every path.

|Path|First decoder on A|First decoder on B|Second decoder on A|Second decoder on B|
|---|---:|---:|---:|---:|
|AA|1|2|1|1|
|AB|1|2|2|2|
|BA|2|1|2|2|
|BB|2|1|1|1|

Both give R = 1, U = 0 and D = 1. The first decoder has zero first-by-second block interaction on every fixed panel. The second has a positive interaction on A and B. Theorems prefix_witness and same_report_different_mechanism prove the equal reported scores and the difference in interactions. Separately, harm_witness gives R = 0, U = −1 and D = 1 when only held performance deteriorates after repetition.

## Extracting the two contributions

For any fixed evaluation panel p define

    Mₚ = [L(BA,p) − L(AA,p) + L(BB,p) − L(AB,p)] / 2
    Iₚ = [L(BA,p) − L(AA,p) + L(AB,p) − L(BB,p)] / 2.

Mₚ is the B-first minus A-first effect averaged over the final block. Iₚ is average cost with different blocks minus average cost with repeated blocks. It is half a signed difference in differences. It vanishes on every panel exactly when the loss table is a sum of panel-specific first-block and second-block effects (additive_iff).

Substitution gives

    R = (M_A − M_B)/2 + (I_A + I_B)/2
    U = I_H
    D = (M_A − M_B)/2 + [(I_A + I_B)/2 − I_H].

Thus D equals the difference in fixed-panel interactions **if and only if** M_A = M_B. Balanced orientations alone cannot enforce that condition.

Use the adaptation panel opposite the final block to compute a descriptive companion contrast from the same paths.

    C = [L(BA,B) − L(AA,B) + L(AB,A) − L(BB,A)] / 2
    (R − C)/2 = (M_A − M_B)/2
    (R + C)/2 = (I_A + I_B)/2

The first decoder gives C = −1 and the second gives C = 1. This separates the two algebraic contributions without fitting additional models. This extra measurement uses the other panel from each comparison.

## Which effects cancel?

|Added cost term|Effect on R|Effect on U|Effect on D|
|---|---|---|---|
|Panel baseline or any second-block × panel term|Zero|Zero|Zero|
|First-block term with the same B-minus-A difference on A and B|Zero|Zero|Zero|
|First-block × panel term|Half the difference in first-block effects across A and B|Zero|Same as R|
|Arbitrary function of the training path alone|Its different-minus-repeated effect|Same as R|Zero|
|Path × panel interaction|Use the decomposition above|Held interaction|Both displayed components can survive|

Theorems changed and D_unchanged_iff cover the additive terms and arbitrary path-only costs. Theorem general_cancellation covers the difference between arbitrary tables. Because the responses are linear, the decomposition also applies to paired learner differences and live-minus-reset contrasts, provided the cell weights and paths agree. Swapping the names of A and B together with their evaluation labels leaves the contrasts invariant.

The algebra proves no causal mechanism inside the network. A first-block effect could reflect retained examples or more general adaptation. A fixed-panel interaction could reflect coverage, timing, interference or other nonlinear responses. The identities cannot establish verbatim memorization, independent works, out-of-source generalization or a claim about statistical uncertainty. They apply to arithmetic means and linear differences of costs. Applying a nonlinear transformation such as exponentiating mean loss before differencing changes the estimand.

## Verification

Run `bash proof.sh` in a Lean 4.23.0 environment with Mathlib v4.23.0. The local check compiled all 20 theorems with warnings as errors. The audit lists only propext, Classical.choice and Quot.sound. The examples are mathematical constructions.
