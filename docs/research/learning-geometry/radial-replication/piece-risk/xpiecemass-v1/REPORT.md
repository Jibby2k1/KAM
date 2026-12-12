# Keeping unseen probabilities fixed recovers most of the damage

The intervention preserves the original current-token probabilities outside S, the set of continuations observed with this token and bit. Inside S it uses the bit model’s conditional distribution multiplied by the original total mass of S. This fixes all complement predictions exactly while changing relative odds inside S. The pair interpolation then retains its original counts and weights.

On 290,816 targets per panel, corrected minus original pair loss fell by 0.01536 nats on XSum but rose by 0.00393 on arXiv. Adjusted savings were [0.01415, 0.01658] and [−0.00574, −0.00212] respectively. The correction beat the repeated current-token control on both, by 0.02044 and 0.00404 nats. The full correction failed the common test. Every one of 4,092 conditional distributions per correction was normalized and equality outside S held exactly.

**Why the sign can flip.** Move a fraction t from baseline P to protected prediction Q. On an observed target with r = Q/P − 1 the log loss change is −log(1+tr). Its average derivative at zero was −0.04361 and −0.02578 on XSum and arXiv. The second derivative is the average of r²/(1+tr)². This positive curvature explains how an initially useful direction can overshoot. These measurements establish no safe transferable weight. Stop full replacement. Estimate a single fraction on separate development data without optimizing it on either of these panels.

[Plan](PLAN.md) · [Reproduction](evaluate.py) · [Scores](scores.csv) · [Decomposition](parts.csv)
