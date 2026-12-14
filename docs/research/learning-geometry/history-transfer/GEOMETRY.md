# Did learning change the answer or its confidence?

![Synthetic three-token trajectory](illustration.png)

Each point in the triangle is a probability distribution. At a corner one token gets everything. Starting at the dark dot, changing only confidence traces the green curve. Turning toward a different answer follows the orange path. The dashed segment identifies a comparison pair. Its drawn length is not a KL measurement.

## What is identifiable?

Work within the tokens already in the prefix or within those still unseen. Let x be baseline logits, y the changed logits and p the baseline conditional distribution. Center x and d = y − x under p. The local inner product is the p-weighted sum of products. It discards arbitrary offsets after centering. For positive baseline variance the scalar

    c = E_p[x d] / E_p[x²]

uniquely minimizes E_p[(d − c x)²]. The residual is orthogonal to x. Squared energies add, but changes in prediction loss need not. Compare the two edited outputs x + c x and x + (d − c x) with both originals. A nonpositive 1 + c can tie or reverse preferences, so count these cases. For nearly flat groups the numerical convention is c = 0 at variance ≤ 1e−14. [Lean proof](proof/Tangent.lean) covers exact algebra with positive variance. The model readout applies the intervention once, after the network.

## A different question for large movements

Let P be the changed distribution, Q the baseline at inverse temperature β, R the original baseline at 1. All use the same conditional support. Because log Q − log R is affine in x, averaging it under P and Q gives

    KL(P ‖ R) = KL(P ‖ Q) + KL(Q ‖ R) + (β − 1)(E_P[x] − E_Q[x]).

The final term vanishes at an interior moment match. The derivative of KL(P ‖ Q) is E_Q[x] − E_P[x], with curvature Var_Q[x]. The [formal identity](proof/Information.lean) assumes normalized weights and the specified log ratio. It does not prove the floating point search or any empirical mechanism. The [numerical probe](finite.py) keeps the remainder at endpoints of [0,16]. The zero endpoint permits ties. A positive scale preserves order. A residual can exist with unchanged ranking.

For x = (1.6, 0.5, −1) and d = (−0.9, 0.8, 0.1), the local prediction for β is 0.178, the finite fit 0.377. Of 0.3261 nats of forward KL, 0.1518 is explained by rescaling and 0.1743 remains. These are constructed numbers. At 1.6 times this change the unconstrained local approximation goes negative. [Figure code](illustrate.py).
