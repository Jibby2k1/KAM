# What makes the advantage shrink?

Before opening the article outcomes, fix a descriptive accounting for the confirmatory half-advantage comparison in PLAN.md. For true-token probabilities s (signed), b (clamped) and c (count), define

    a = log s − log b
    h = log(s + c) − log(b + c)
    r = h − a/2
    z = log c − (log s + log b)/2.

A positive a means signed training helped. For a nonzero, h has the same sign as a. The absolute saving retained exceeds half exactly when z is negative. The signed residual r is the difference in log cosh gaps proven in proof/JointMix.lean. The proof is about target probabilities. It does not identify a deployable routing decision, since the correct token is unknown at prediction time.

Split by the signs of a and z. Measure target share, contributions to a, h, and r using the common denominator of all targets, plus the within-cell ratio of summed absolute mixed to neural differences. Retain exact ties and boundary cases. Show both scorers separately. The four nonboundary cells distinguish lost advantages from reduced harms. Use all 24 paired fits with equal document weight. Assert agreement with the primary estimates and the per-token identities. These exploratory attributions have no promotion rule. Neither an arithmetic decomposition nor pre-existing count support identifies learned features.
