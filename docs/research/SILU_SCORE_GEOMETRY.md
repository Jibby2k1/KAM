# A ranking that norm-preserving SiLU changes

Take two keys that point along the same diagonal in opposite directions, (k_+=(t,t)) and (k_-=(-t,-t)), for (t>0). Take two queries pointing in opposite directions along the other diagonal, (q_A=(t,-t)) and (q_B=(-t,t)). Both original queries are perpendicular to the keys, so both rankings are ties.

Now apply SiLU to each coordinate and rescale each vector to its original length. The keys still point along their original directions. Both queries rotate toward the positive key because (operatorname{SiLU}(t)+operatorname{SiLU}(-t)>0). Each query now prefers (k_+). This result holds for every positive (t) under the exact real-valued map, and the figure uses (t=1).

![Opposite queries favor the same positive key after norm-preserving SiLU](../demo/media/silu-score-geometry.png)

More generally, any bias-free dot score obeys (s(-q,k_+)-s(-q,k_-)=-[s(q,k_+)-s(q,k_-)]). Two opposite queries therefore cannot share a strict preference under the same fixed keys with that score. The same restriction applies to a bias-free bilinear score. Here the restriction disappears even though lengths are held fixed. A surrounding encoder can learn a different representation, and the two-key example gives a capacity comparison conditional on these inputs. It supplies no estimate of a learned model's use of this capacity or of any pretraining gain.

Lean 4.23.0 verifies the bias-free restriction, the identity ties, and the strict SiLU preference for both queries. The proofs compile with warnings treated as errors. [Lean source](SiLUScoreGeometry.lean) · [Axiom audit](../../scripts/replay_inputs/silu_score_geometry/lean-verification.txt) · [Figure generator](../../scripts/replay_inputs/silu_score_geometry/plot.py)
