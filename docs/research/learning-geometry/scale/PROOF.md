# What the two keys can express

These arguments are analytic. The earlier machine-checked CubeParity result concerns simultaneous sign reversal. Here we change magnitudes and hold the third coordinate fixed.

## The affine obstruction

At fixed h and magnitudes a,b>0 let Dq be the average of st q(sa,tb,h) over independent fair signs s,t. With fixed keys and an affine query, the difference between the two dot scores is affine, even with a linear residual branch. Consequently Dq=0. For the binding target Dq*=ab. This also gives a loss bound.

Write p± = σ(.6h ± ab) and m=(p+ + p−)/2. Convexity of softplus about logit(m) gives mean conditional loss at least H(m) plus the average of (m−p)q, which vanishes because m−p is proportional to st. H is binary entropy in nats. Thus the cost above Bayes on each rectangle is at least H(m)−[H(p+)+H(p−)]/2 > 0 by strict concavity. This rectangle bound allows the constant prediction to vary between rectangles. It need not be globally sharp. Averaging Dq with weights ab gives the numerator of the study ratio.

## An exact symmetry that a finite SiLU query cannot learn globally

Let T(x,y,h)=(4x,y/4,h). The Bayes binding logit is invariant. If any globally L-Lipschitz logit is invariant everywhere under T, then for fixed x,h and any y,y' its difference in value is at most L|y−y'|/4^n by applying T n times. Send n to infinity. Applying the inverse likewise removes x. Only h remains. Invariance of probabilities implies invariance of finite logits since sigmoid is injective. A finite affine plus finite SiLU branch with finite weights is globally Lipschitz since |SiLU'(z)| ≤ 1+|z| exp(−|z|) ≤ 1+1/e. The same reasoning includes the ordinary MLP. This is an exact global statement. It does not imply failure on any bounded test panel.

## Constructive limits of the obstruction

A supplied xy coordinate lets affine dot attain q*=xy+.6h exactly and bypasses the global Lipschitz premise in raw coordinates. Even without supplying it, four bias-free units suffice to approximate q* uniformly on any fixed bounded box. Put S(z)=SiLU(z)+SiLU(−z)=z tanh(z/2). Use

    qε = .6h + [S(ε(x+y)) − S(ε(x−y))]/(2ε²).

The leading term S(z)=z²/2+O(z⁴) gives xy. More explicitly |tanh u−u| ≤ |u|³/3 by integrating tanh², so the error is bounded by ε²[(x+y)⁴+(x−y)⁴]/48. Hence even a box containing both shifted panels permits arbitrarily small logit error. This construction can require very large readout weights and says nothing about reaching them by gradient descent. Conversely at fixed ε>0 along T iterations with x nonzero the two S arguments become arbitrarily close. S is Lipschitz so the interaction decays to zero. Good approximation near training support cannot certify unbounded extrapolation.
