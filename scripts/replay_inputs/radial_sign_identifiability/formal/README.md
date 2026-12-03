# E705 What observed ranking signs identify about a shared offset

Add an unknown common scalar \(\alpha\) to the fixed base scores in group \(X\). Group \(Y\) retains its base scores. A strict observed \(X\)-over-\(Y\) win gives the lower bound \(\alpha>s_Y-s_X\). A strict \(Y\)-over-\(X\) win gives the upper bound \(\alpha<s_Y-s_X\), with the base scores indexed by their groups. Within-group comparisons check fixed base-score consistency and leave \(\alpha\) unconstrained.

The exact feasible set uses the greatest exposed lower bound and least exposed upper bound. Endpoints supplied by strict comparisons are open. With one or both types of cross-group comparisons absent, the corresponding endpoints are unbounded. An exact cross-group tie identifies the base gap, subject to consistency with every other observation. An exact within-group tie checks only the base scores. Exposing additional pairs intersects their constraints with the existing version set. This includes imposing held signs when those signs are known.

## Sharp held write uncertainty

Let \(Z_X,Z_Y>0\) be the held query's group partition sums, and let \(\mu_X,\mu_Y\) be the corresponding fixed conditional group means of the value payload. The group mixture weight and write are
\[
q(\alpha)=\sigma(\alpha+\log Z_X-\log Z_Y),\qquad
g(\alpha)=q(\alpha)\mu_X+(1-q(\alpha))\mu_Y.
\]
The proof expands the frozen softmax over the two groups and checks that the normalized conditional value means stay fixed. On a nonempty strict version set, its exact image in group mass is \((q_L,q_U)\). A missing lower bound uses \(q_L=0\), and a missing upper bound uses \(q_U=1\). Every interior mass is attainable. The full vector read follows that open segment. If the two conditional means agree, all admissible writes coincide. With distinct scalar means, the sharp open read interval uses the smaller and larger of the two endpoint mixes.

For general normed real value vectors, the supremum of pairwise write differences in norm is
\[
(q_U-q_L)\|\mu_X-\mu_Y\|.
\]
Strict observations allow arbitrary approach to this bound. Distinct means rule out attainment of the supremum on the open set. Exact cross-group ties can collapse the parameter and read to a singleton.

For finite offset bounds \(L<U\), let \(\eta_L=L+\log Z_X-\log Z_Y\) and \(\eta_U=U+\log Z_X-\log Z_Y\). The checked identity
\[
q_U-q_L=
-\operatorname{expm1}(L-U)\,\sigma(-\eta_L)\,\sigma(\eta_U)
\]
permits a stable evaluation when naive sigmoid subtraction rounds to zero. Evaluate each log partition by log-sum-exp. Evaluate \(\sigma(s)\) as \(1/(1+e^{-s})\) for \(s\ge 0\) and \(e^s/(1+e^s)\) for \(s<0\). The exact interval and supremum formulas are independent of a chosen floating-point implementation.

## Exact witnesses

Two observed cross-group comparisons have opposite winning groups, each with base odds \(4{:}1\) in favor of its observed winner. They admit precisely \(-\log 4<\alpha<\log 4\), which includes \(\alpha_-=-\log 2\) and \(\alpha_+=\log 2\).

| Held base odds X vs Y | Held order at \(\alpha_-\) and \(\alpha_+\) | X-indicator writes |
| --- | --- | --- |
| \(4{:}1\) | X wins in both worlds | \(2/3,\;8/9\) |
| \(1{:}1\) | Y wins, then X wins | \(1/3,\;2/3\) |

For equal held bases, the full admissible open write interval is \((1/5,4/5)\). The two-world difference with unchanged held ranking follows with the same fixed X-indicator payload in both worlds.

The calculation uses standard logistic identities. Its scope is identifiability of writes from exact observed comparisons for one shared scalar, fixed group memberships and base logits, and fixed values. Learning an offset, observing noisy or rounded ties, and inferring unstated comparisons require separate evidence.

## Replay

Run with Lean v4.23.0, built Mathlib v4.23.0 and Python 3.11 or later.

    ./check.sh /absolute/mathlib /absolute/lean /absolute/python3.11

The detached replay checks 47 public Lean theorems and the independent 448-panel rational fixture. The fixture verifies 29,357 exact sign probes, 3,584 probes approaching the sharp held endpoints, both ranking witnesses, and a stable tail-gap example.
