# Equal-budget byte embeddings

Each model takes a byte as input and predicts the next byte from 256 possibilities. Input vectors and output classifiers are products of byte codes and projections into the 32-dimensional decoder space. The projections are always independent.

| Design | Learned byte codes | Learned projections | Total embedding weights |
|---|---:|---:|---:|
| Shared | 256 × 18 | 2 × 18 × 32 | 5,760 |
| Separate | 2 × 256 × 10 | 2 × 10 × 32 | 5,760 |

Sharing allows more dimensions per table. Separate codes allow input and output byte distinctions to diverge. The concatenated input and output tables have rank at most 18 with sharing and 20 without. Individual ranks are capped at 18 and 10 respectively. The comparison tests the choice under a fixed budget. It cannot isolate tying at fixed width. Factorization also introduces redundant parameters. At generic full rank, the effective matrix families have dimensions 18(256 + 64 − 18) = 5,436 and 2 × 10(256 + 32 − 10) = 5,560. Neither family contains the other.

Both start from the same ten active code dimensions. The shared model has eight extra random code columns with zero initial projection rows. Separate models use fixed zero padding for matching matrix shapes. Initial logits agree within query. The first gradient on the common code is the sum of both roles' gradients. The eight extra shared code columns receive zero initial loss gradient, but both sets of projection rows can move immediately. We track how much squared singular value mass lies outside the best ten common directions after normalizing the two tables to unit Frobenius norm and concatenating their columns. This measures joint dimensionality, without identifying a causal mechanism.

## Training and evaluation

Train every weight from scratch. Both query choices use the same two causal blocks, four heads, width 32, SwiGLU hidden size 75, sinusoidal positions and independent input and output projections. The nonlinear KAM component applies SiLU to each projected query and restores its original norm before dot attention. Keys and values are unchanged. There is no separate memory bank. The decoder trunk has 23,372 weights.

Seeds 7631–7634 each use the previous experiment's permutation of the same WikiText-103 raw training tape (Salesforce, Wikipedia text, CC BY-SA 3.0). Each update uses 32 article-bounded windows of 128 next-byte targets. AdamW runs at 0.001 with weight decay 0.01 in float32. The primary budget is 2,048 updates and the single longer check continues without restart through 4,096. No model selection.

Evaluate the same 1,272,448 WikiText targets across 61 test articles and 1,186,944 transfer targets across 128 Congressional Research Service reports from EveryCRSReport. Transfer uses the last 128 targets per window. Both panels were previously examined. Average bits per byte across seeds, then exponentiate base two for byte perplexity.

Interaction is the separate query gain minus the shared query gain. Each gain is dot loss minus nonlinear loss. Independently resample whole seeds and document groups with replacement in 20,000 draws, retaining paired arms and recomputing denominators. Report pointwise 95% percentile intervals and seed-only t sensitivity. The registered decision needs both endpoints above +0.005 bits per byte at the lower interval limit or below −0.005 at the upper limit. Practical equivalence requires both intervals inside those limits. Other cases are inconclusive. A query win requires a lower gain limit above 0.005 and positive gains on every seed at both budgets. The two sources are judged separately.
