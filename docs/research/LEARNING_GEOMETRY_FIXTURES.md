# Two worked examples in retrieval geometry

## What normalization can hide from a reader

A normalized dot product measures the angle between query and key. Take
query (e_1=(1,0)) and key (a(1,-1)) for any (a>0). Normalizing
the key removes (a), giving the same score (1/sqrt{2}) at every
scale.

Apply SiLU before normalization. The magnitude ratio of the negative
second coordinate to the positive first coordinate is (e^{-a}).
The squared score is therefore (1/(1+e^{-2a})). Larger (a) moves
the key closer to the query direction and increases its score. The
scores are positive in this example, so the squared and ordinary score
rankings agree. SiLU on the query preserves its direction here.

This is a representational distinction on two-dimensional features
along a fixed ray. Keys that differ only in scale can also encode
irrelevant variation, so the usefulness of the new ranking depends on
the data and objective.

![A normalized dot product keeps the same score across a ray. SiLU before normalization moves larger keys toward the query.](../demo/normalized-address-rays.png)

[Lean derivation](NormalizedAddressGeometry.lean) · [Axiom audit](normalized-address-axioms.txt)

## What the deployed mixture can hide from an optimizer

Suppose the native decoder and memory each assign 50% to a token and
their mixture weights are both 50%. Moving the two probabilities by
(+u) and (-u) leaves every deployed prediction in this binary
example unchanged, even at a finite step. At (u=0.20), the native
prediction moves from 50% to 70% while the mixture stays at 50%.

For a change (t) from 50%, the exact old-to-new KL is
(-rac12log(1-4t^2)). For small changes (u,v), the resulting local
KLs are ((u+v)^2/2) for the mixture and (2u^2) for the native
prediction. Adding the second with a positive weight gives a
quadratic form that vanishes only at (u=v=0). The conclusion is
about sensitivity to component movement. Ground-truth likelihood
depends on which tokens receive that movement.

![Old-to-new KL has a zero valley for equal and opposite moves. Adding native KL closes that valley.](../demo/dual-view-kl.png)

[Lean cancellation and quadratic null-space calculation](DualViewFisher.lean) · [Axiom audit](dual-view-fisher-axioms.txt) · [Independent NSF optimizer comparison](JOINT_SUPPORT_TRAINING.md)
