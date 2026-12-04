# How much can one direction differ when average subspace overlap is high?

With rank r, let A be the mean squared principal cosine. The individual squared losses are the squared sines, which lie between zero and one and sum to r(1−A). A particular squared loss is at most the smaller of one and that sum. The checked construction attains this upper bound by placing as much of the sum as possible in one direction and distributing any remainder over the others. Any such scalar list is realized by two subspaces in at least 2r ambient dimensions, using independent coordinate planes for the angles. The Lean file verifies the finite loss sums and saturation, with the linear-algebra realization given here.

In 64 dimensions, 63 matching axes and one perpendicular axis give affinity 63/64 ≈ 0.9844. The bad direction is completely lost under projection even though the average is near one. This example gives no evidence that the trained spaces have such an outlier. Their maximum principal angles come from the exact checkpoint receipt. [Measured worst-direction geometry](../NOTE.md)

With Lean 4.23.0 and the Mathlib v4.23.0 build, compile [AffinityTail.lean](AffinityTail.lean) with warnings treated as errors. The [exact axiom audit](lean-axioms.txt) reports only propositional extensionality, classical choice and quotient soundness for the four statements.
