# Observable retrieval geometry and finite logit changes

Let the query feature (q(x)) live in a vector space (E). Each key supplies a covector (k_i:E	omathbb R), and the score is (k_i(q(x))). Let (Jv) be the query feature tangent produced by input direction (v). At a fixed bank with normalized weights (p), the prediction depends on the centered vector of score tangents. Its directional Fisher quadratic is

[
G(v) = operatorname{Var}_{isim p}ig[k_i(Jv)ig].
]

In Euclidean coordinates this is (v^{mathsf T}J^{mathsf T}operatorname{Cov}_p(k_i)Jv). For any invertible linear map (T), take (q'=Tq), (J'=TJ), and (k_i'=k_icirc T^{-1}). Every score and score tangent is unchanged. The same holds after a shared key translation because it adds one common score shift. Euclidean query covariance and (J^{mathsf T}J) can change under (T). The checked example stretches one coordinate by 4,096 and preserves the Fisher quadratic. This concerns a reparameterization of the fixed dot pairing. A separately applied unit normalization or Euclidean penalty is an additional operation and can break the equivalence.

With strictly positive (p_i), the observable quadratic is zero exactly when every pair of covectors agrees on (Jv). Equivalently every key difference relative to one reference annihilates (Jv). If the differences separate the feature space, the null condition is exactly (Jv=0). Otherwise the induced geometry is defined by the bank's comparison subspace. It can miss nonzero feature displacement.

## A finite perturbation bound

Hold the key roster fixed. For a finite logit change (a_i) define (Z(t)=sum_i p_i e^{t a_i}) and (p_t(i)=p_i e^{t a_i}/Z(t)). The first derivative of (log Z) is the mean of (a_i) under (p_t), and the second derivative is its variance. The KL divergence from the original probabilities to the changed probabilities is (log Z(1)-sum_i p_i a_i). [Exponential-family covariance derivation](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf) · [Related curvature bounds in logistic regression](https://arxiv.org/abs/0910.4627)

For (R=max_i a_i-min_i a_i), the change of measure satisfies (e^{-tR}p_ile p_t(i)le e^{tR}p_i) for (tge0). The variance minimizes the weighted squared distance to a constant. Pointwise probability domination therefore bounds the variance with the same factors, rather than their squares. Taking the largest factors on ([0,1]) and applying a second-order Taylor bound proves

[
rac{e^{-R}}{2}operatorname{Var}_p(a);le;
D_{mathrm{KL}}(p|p_1);le;
rac{e^R}{2}operatorname{Var}_p(a).
]

The range and variance are unchanged by a shared logit offset. The bounds approach the local Fisher approximation as the range shrinks. For a nonlinear query map, the formula uses the actual finite score change. The tangent approximation requires control of the neglected nonlinear displacement. Hard-mask or shortlist changes require a separate support analysis. These statements concern distributions over a common bank and do not model the later decoder.

Complete compilation covers the invertible dual transformation, null directions, optimal center, normalized tilt envelopes, the exact first and second derivatives, the KL identity, and the finite two-sided bound. The preceding two local gauge and finite comparison identities are already counted in the repository's original audit. This package adds 28 statements and imports the exact existing [conditional route Fisher source](ConditionalRouteFisher.lean). The independent generated fixture uses exact rational covariance and tilt tests, plus separate decimal KL checks. [Compiler axioms](lean-audit.txt) · [Fixture replay](exact-fixture.json)

## Replay

Use Lean 4.23.0, built Mathlib at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11 or newer.

```sh
sh check.sh "$MATHLIB" "$LEAN" "$PYTHON"
```
