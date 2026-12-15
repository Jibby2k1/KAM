# The strongest weights and the strongest directional pattern disagree

In the first block of the original random-perpendicular model, **90.7%** of coefficient energy went toward adding two features. Yet **70.3%** of the response variation as we rotated the input came from a pattern that repeats twice per turn. For perpendicular projections, that pattern comes from the *difference* between the feature weights.

![Angular correlation of the learned corrections and their evolution during training](turn.png)

The rings show how similar the correction is to itself after rotating through the marked angle. We subtract its average around each circle before comparing. Teal means similar and rust means opposite. Each ring averages over starting angles, planes pooled by energy, then 16 starts. A half turn gives the same response by construction. A quarter turn shows what training changed. Checkpoints on the right are evenly spaced for readability.

## Why the two percentages can coexist

The [earlier coefficient measurement](../paired-directions/) compares the squared lengths of the sum and difference of two output columns. It includes no inputs. Here we find the intersection of the two learned hinge lines and draw a circle around it. We measure only the added correction and subtract its value at the intersection. For the original random-perpendicular first block, the constant part around the circle accounts for 96.8% of that field's squared energy. The twice-per-turn percentage describes what remains **after subtracting that angular mean**. These are distinct denominators.

For two perpendicular projections, absolute cosine and absolute sine have opposite twice-per-turn components but identical four-times-per-turn components. Adding the features cancels the former. However, the amplitude of the former starts out five times as large. In energy units that gives a factor of 25.

    twice-per-turn power / four-times-per-turn power = 25 × (1 − s) / s

Here s is the coefficient share devoted to addition, with nonzero sum power. If s = 0.90, the ratio is about 2.78. The fourfold component only overtakes the twofold component above 25/26, about 96.15%. The formula compares two frequencies and excludes the remaining ones. Learned directions can depart from perpendicularity. We used their actual angles for every empirical estimate.

## How much did training change?

| Original model at update 512 | Sum share | Twice per turn | Four times | Higher | Quarter-turn similarity |
|---|---:|---:|---:|---:|---:|
| Random perpendicular, block 1 | 90.7% | 70.3% | 26.9% | 2.7% | −0.425 |
| Random perpendicular, block 2 | 84.8% | 80.2% | 17.7% | 2.1% | −0.623 |
| Sum and difference, block 1 | 90.9% | 70.1% | 27.2% | 2.7% | −0.419 |
| Sum and difference, block 2 | 84.6% | 80.3% | 17.6% | 2.1% | −0.623 |

In all 16 starts, both blocks and both initializations, twice-per-turn power exceeded four-times-per-turn power at the final checkpoint. In the first random-perpendicular block the gap was 43.4 percentage points [36.7, 50.1]. Restoring perpendicularity while retaining the learned column weights reduced the twice-per-turn share by just 1.19 points [0.83, 1.55].

[Subtracting initial means during training](../query-centering/) increased the same share by 23.4 points [20.2, 26.7]. Subtracting a constant from a *fixed* correction cannot change these mean-subtracted patterns. Training with a different origin changed the learned function. It did not meet the threshold for a prediction improvement.

## Limits and checks

This is a geometric probe of saved parameters. The circles sample directions equally. The model's actual queries need not occupy these directions equally or even reach the hinge intersection. A twice-per-turn pattern does not establish binding, semantic understanding or a causal prediction benefit. The quarter-turn correlations are descriptive follow-ups.

We examined 46,080 plane snapshots across six training conditions, two blocks, 48 planes per block, five nonzero checkpoints and 16 starts. The largest projection condition number was under 1.31. The zero readout at initialization has no defined power fractions. A second calculation evaluated the biased maps on 1,024 angles at two frame offsets. Maximum discrepancy from the analytic power calculations was below 0.000031. We also checked the full rotation curves with a 1,440-angle Fourier calculation. Intervals resample starts together across conditions, using 100,000 draws and Bonferroni adjustment over 16 post hoc contrasts. Signs require 13 agreeing starts and an interval excluding zero.

[Derivation and checked identities](DERIVATION.md) · [All checkpoints](shape.csv) · [Adjusted tests](gates.csv) · [Rotation curves](orbit.csv) · [Plot](plot.py). O and P denote the initializations, N original, C centered, H reflected. CSV shares are fractions. The variance column sums plane variances per block before averaging starts.
