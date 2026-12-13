# How many gradients must turn?

This post hoc diagnostic compares the candidate gradients x and y at the same weights along the reflected training trajectory in the first layer during the last 512 updates. The angle is between x and y, before reflection. It is not an angle between parameter updates.

Let a zero-norm observation contribute zero to the mean cosine m. Let Z upper bound the fraction with either norm zero. For threshold t ≥ 0, let p be the fraction of all observations that have two nonzero norms and cosine below t. The worst possible cosine in p is −1. All valid observations outside p contribute at least t. Thus the true mean is at least t(1−Z−p)−p. If that mean is at most m+δ, then

    p ≥ (t − m − δ − tZ)/(1 + t).

[Lean proof](TurnBound.lean) verifies this counting argument from individual bounded real observations. [Axiom audit](audit.log) used Lean 4.23 with warnings treated as errors. It does not verify GPU arithmetic.

With t = 0.70710 (slightly below the cosine of 45 degrees), Z the sum of both measured zero rates, and δ = 0.00001 as a sensitivity assumption, the nine equal-size reflected runs give a mean lower bound of 17.235% on turns greater than 45 degrees. Individual lower bounds range from 15.466% to 18.857%. The original gradient gives a vacuous lower bound. This does not establish a difference in turn rates. The numerical slack is assumed, not certified. Each additional 0.001 slack reduces the unclipped lower bound by about 0.059 percentage points. Counts include repeated tokens, heads and checkpoints. The statement is descriptive of recorded training, with no independence or transfer claim.

[Calculation](../bound.py) · [Per-start bounds](../angle_bound.csv)
