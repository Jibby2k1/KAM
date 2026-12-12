# When does changing the copy weight help?

The gate sees the visible text, the earlier bank and the short decoder's current prediction. It outputs one number, the fraction of probability assigned to the same one-token copy rule used by the baseline. The copy rule looks for the last visible token in the bank and counts which tokens followed it, with multiplicity. With no match it uses bank frequency. The last bank token cannot act as a key because its continuation would be outside that bank. Copy candidates never come from the target window.

## The identity

Write p for the short decoder, C for the copy law and a for the learned weight. The prediction Pₐ = (1 − a)p + aC sums to one because both laws sum to one. Write b for the calibrated baseline's weight. On a target y the gain in natural log loss is

    Lᵦ − Lₐ = log(Pₐ(y) / Pᵦ(y))
             = log(1 + (a − b) [C(y) − p(y)] / Pᵦ(y)).

This follows by subtracting the two mixtures. It is positive precisely when the weight change and C(y) − p(y) have the same sign. For a token absent from the bank, C(y) = 0. The penalty against the short decoder is then −log(1 − a), and the saved loss relative to copy is log((1 − a)/(1 − b)). This same penalty applies to tokens present in the bank but missing from the matched continuation slots. The prespecified nonrepeat endpoint counts only absence from the entire bank. It does not require absence from the shorter prefix.

The conditional gains combine as

    overall gain = repeat fraction × repeat gain
                 + nonrepeat fraction × nonrepeat gain.

The gate is a 1,217-parameter neural network with 36 inputs, 32 tanh hidden units and one output z. It uses a = .95 sigmoid(z + offset). For R = C(y)/p(y), the derivative of loss with respect to z is

    a (1 − a/.95) (1 − R) / (1 + a (R − 1)).

The training code uses automatic differentiation. A separate analytic check verifies this derivative on a range including R = 0.

## What stays fixed under each sham

The correct prediction and its two controls all use the same p, key matches, slot weights and intact gate. One control cycles tokens within equal byte-width classes using a bank-seeded permutation. The second rotates the values by half the slot count rounded down. Retain unchanged or repeated values. Thus the total probability assigned through the memory component stays a, the raw bank histogram stays fixed, and the allocation across token identities can change. For the swapped law C′,

    Pₐ − P′ₐ = a (C − C′)
    TV(Pₐ,P′ₐ) = a TV(C,C′).

TV denotes half the sum of absolute probability differences. Absent-target losses are identical under each swap. The gate sees the original memory when forming its weight, so these swaps isolate the direct effect of returning the correct values conditional on that weight. They do not simulate a coherent rewrite of the source.

## How the gate is chosen

For each of three frozen decoder seeds, the comparison uses 109,449 fit targets from 128 Web hosts, 57,173 calibration targets from 64 other hosts, and evaluation on the same previously opened Web, APNIC and DataCite panels. The added bank covers 510–515 bytes before the ordinary 509–512 byte prefix. Exact window hashes and Web host partitions are checked for separation. This does not rule out near-duplicates or pretraining exposure.

The baseline chooses a copy weight by longest matching suffix length (0, 1, 2 or at least 3) on fit and then calibrates one multiplier. The neural gate learns from fit log loss. Its features describe the strength of recent matches, how concentrated the possible continuations are, local overlap with memory, the decoder's confidence and agreement between its prediction and the copy distribution. No future token or source label is a gate feature. A single offset per fitted model minimizes calibration loss subject to a calibration nonrepeat penalty no greater than 80% of baseline. No test-time quota applies. Another control scales the baseline uniformly to match the learned gate’s calibration penalty exactly. An additional comparison removes the penalty constraint when selecting the offset. A text-only ablation excludes all decoder features. A continuous four-bin control optimizes each bin's weight on fit without the historical grid or subsequent rescaling.

The final epoch decides. Earlier snapshots use separate calibration and describe training. Mean loss is pooled over targets, with paired seeds averaged within each group. Each source uses 24,000 paired bootstrap samples of its Web hosts or publisher dates. Sampled conditional metrics use the matching sampled denominators. The decision requires positive gains in each seed and positive lower 95% endpoints for both overall and nonrepeat loss on every source. Apply the same rule to overall gains against the two value swaps and no memory for the content check, and against uniform scaling for the adaptive-weight check. All intervals condition on these fits. Secondary comparisons are descriptive.

## Files

In the score files, methods gives natural loss in nats per target, gain against no memory, repeat gain and nonrepeat damage in millinats, and memory weights as fractions. The vs section gives the learned gate's advantage over each comparator. Contributions use the all-target denominator. Exchange reports the effects of each sham, total variation and the fraction of observed probabilities changed by more than 1e−12 in log space. Slices partition by gate direction or by continuation support within repeat targets. The step-8,704 ordinary-decoder check refits all methods independently on the same data and is a sensitivity analysis.
