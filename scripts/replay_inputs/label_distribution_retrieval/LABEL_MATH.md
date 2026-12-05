# Why independent labels change the retrieval incentive

Let each record carry a signed binary value \(z_i\in\{-1,1\}\). Fix the query and its address. Write the raw answer margin as \(c+g\sum_i p_i z_i\), with a bias \(c\), signed value orientation \(g\), and nonnegative row weights that sum to one. The target row weight is \(p\). Address weights are independent of which values are assigned.

If the four labels are uniform subject to two of each sign, the target and any other record agree in two out of six assignments. Their signed cross-moment is \(-1/3\), even though each marginal is fair. The expected margin aligned with the target is then \(g(4p-1)/3\). A reader with negative \(g\) can therefore have a positive mean signal by suppressing the correct record below one-quarter of the attention. Under independent fair labels the corresponding cross-moment is zero and the aligned margin averages \(gp\). A mixture using independent labels in fraction \(d\) has expected aligned margin

\[
g\,\frac{(4-d)p-(1-d)}{3}.
\]

Any partial mix leaves a range of sufficiently small target weights where an inverted value response can exploit the remaining balanced examples. This is an expected signed margin on the uniform balanced ensemble, rather than a claim about the optimizer or a training threshold for the historical checkerboard-skewed tape.

![Expected aligned margin versus target weight and fraction of independent labels](../../../docs/demo/media/label-support-bound.png)

## A loss floor and a diagnostic without an address label

Fix all non-target labels and change only the target label. When \(g\leq 0\), changing the target from negative to positive cannot increase its raw margin. Thus the reader cannot get both labels strictly correct. The mean logistic loss of the two equally likely labels is also at least \(\log 2\). One proof uses the tangent \(\log(1+e^{-m})\geq\log 2-m/2\) and the nonpositive shift in aligned margin. The held label-intervention panel, which exhausts the assignments, makes that counterfactual observable.

When every record has the same payload, every weighted mixture equals that payload regardless of the route. Uniform-label examples can train the polarity and bias of a shared value reader. They contain no information about which address to pick for that individual answer. Whether their gradients are enough to redirect the rest of learning remains an empirical question.

Lean 4.23.0 verifies the exact finite assignment counts, the mixed expected-margin identity, the uniform-payload invariant, and the logistic loss floor with warnings as errors. [Lean source](LabelSupport.lean) · [Axiom audit](lean-verification.txt) · [Figure generator](plot_bound.py)
