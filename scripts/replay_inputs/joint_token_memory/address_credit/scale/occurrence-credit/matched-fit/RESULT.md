# Equal sharing across repeated tokens does not clear the matched training criterion

Equal sharing changes the direction of the auxiliary gradient, yet neither matched score-norm comparison yields a reliable improvement in held next-token loss or retrieval. We trained one width-192 decoder per arm and seed for 8,388,608 targets. All conditions use the same forward loss, token labels, batch order, schedule and inference code, with three paired seeds. The held test contains 196,608 targets from 1,389 host groups and has been used for earlier mechanism tests.

| Training arm | Test perplexity | Eligible retrieval |
|---|---:|---:|
| Dot, ordinary likelihood only | 319.06 | 31.56% |
| Shifted address labels | 325.43 | 30.13% |
| Correct labels, original credit and norm | 307.86 | 39.02% |
| Correct labels, equal sharing | 308.07 | 38.84% |
| Correct labels, equal sharing at restored norm | 308.33 | 38.88% |
| Correct labels, original direction at smaller norm | 308.31 | 38.95% |

Positive differences below favor equal sharing at the matched score-gradient norm. Intervals pair hosts and seeds. The frozen rule uses a host interval above zero, at least two positive seeds, and an improvement of at least 0.002 nats/token at each norm.

| Score-gradient norm | Likelihood gain (nats/token) | Eligible retrieval gain (percentage points) |
|---|---:|---:|
| Original | −0.00151 [−0.02408, 0.02006] | −0.14 [−0.47, 0.17] |
| Smaller | +0.00077 [−0.01134, 0.01061] | −0.11 [−0.35, 0.14] |

Neither comparison clears the threshold on test or validation. The original assignment still improves over NLL-only dot by +0.03574 [0.01469, 0.07160] nats/token and +7.46 points of eligible retrieval on test. The equal-sharing result leaves the objective-level effect intact while leaving the best allocation of credit within a repeated token class unresolved. The intervals also admit effects larger than the target threshold in either direction. They do not establish equivalence.

At the final restored-norm checkpoint, the three diagnostic query-gradient cosines versus the original direction ranged from 0.906 to 0.915. Diagnostic score-gradient norms matched to about one part in a million. The query parameter gradient norm still differed from the corresponding original direction by a factor of 1.002–1.071. The distinction matters because the score gradient is mapped through a learned Jacobian and then processed by the optimizer. A [Lean-checked two-dimensional example](ScoreGradientNorm.lean) gives two unit directions that become different lengths after a diagonal Jacobian. With diagonal entries 1 and 2, the squared lengths become 1 and 4. This is a statement about the control's scope, separate from the measured outcomes.

The HPG device qualification reproduced the original 12-step optimizer segment. Nine new fits and all 18 scoring tasks completed. The reported archived dot, shifted-label and original-correct test scores match the original per-host receipts before aggregation. The figure shows held likelihood and retrieval across checkpoints, plus the norm and cosine trajectories on fixed diagnosis batches. Upper bands pair hosts and seeds and lower bands show ranges across seeds.

- [Frozen training protocol](FIT_PROTOCOL.md)
- [Aggregate results and gradient trajectories](fit-summary.json)
- [Lean audit](ScoreGradientNorm.audit)
