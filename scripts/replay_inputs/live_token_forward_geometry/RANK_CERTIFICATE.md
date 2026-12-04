# What an evidence rank says about a hard shortlist

The score experiment compares annotated evidence tokens with tokens from a chosen foil sentence. Its rank statistic is the fraction of pairs where the evidence token scores higher, counting ties as half. That describes the relative ordering of those two spans. It also leaves other visible keys free to fill all four selected positions. [Source and intended readout](SOURCE_PROTOCOL.md)

Consider one evidence key with score 1, one foil key with score 0 and four other keys with score 2. Every evidence–foil comparison is correct. The shortlist takes the four score-2 keys. The exact Lean example verifies both facts. [Machine-checked statements](../../../docs/research/RankBudgetEvidence.lean) · [Compiler and axiom audit](../../../docs/research/rank-budget-evidence-lean-audit.txt)

## A bound when every background key is measured

Take $G$ evidence keys, $B$ background keys and a top-$k$ shortlist. Write $h$ for the number of selected evidence keys, so $k-h$ selected keys are background. Every selected background key scores at least as high as every omitted evidence key. That accounts for $(G-h)(k-h)$ distinct evidence–background comparisons where the evidence cannot win. Each such comparison contributes at least half a loss, or a full loss at a strictly separated cutoff. For a nonempty evidence and background set, the all-background AUC is therefore at most

$$1-\frac{(G-h)(k-h)}{2GB}$$

with ties allowed. For a strict cutoff the factor of two in the denominator drops. This arithmetic also works on represented finite scores. Since no-hit means $h=0$, an all-background AUC above $1-k/(2B)$ forces at least one selected evidence key under the tie-aware rule. With 800 background keys and a top-four budget, the sufficient threshold is above 0.9975. A direct support-hit measurement tells us more at ordinary score gaps. The theorem uses the entire allowed background set for that final implication.

For the forward comparison, report the registered foil-span rank, all-background rank and actual evidence membership separately. The rank statistics test scoring behavior. The membership statistic tests which values the adapter can access from the annotated token positions at that query. Answer behavior and causal use of those values require their own comparisons.

## A same-article control removes a score offset from the direct comparison

Take gold scores 0 and 6, unannotated scores 2 and 4 from the same article, and a foil score of 0. Subtract 1 from every score in the gold article. The gold-to-foil rank has one win out of two and the null-to-foil rank has two. The difference is −0.5. Subtract 5 instead. Gold still has one win, the null has none, and the difference is +0.5. The direct gold-versus-null rank is 0.5 under both shifts. Lean verifies the example and the more general invariance of direct rank under a common strictly increasing transform. It also proves that evidence dominating the null at every foil threshold is sufficient to rule out a negative cross-article difference from a common shift. [Proof and exact example](../../../docs/research/RankBudgetEvidence.lean)
