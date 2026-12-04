# Verify the fixed-readout residual decomposition

For one recorded decoder block, let \(x\) be the input residual, \(a\) the attention output, \(y\) the issued first merge, \(m\) the MLP output, and \(z\) the issued second merge. Define the exact discrepancies \(e_a=y-(x+a)\) and \(e_m=z-(y+m)\). These definitions refer to represented inputs and outputs, regardless of which numerical operation issued them. For any additive readout \(L\),

\[
L(a)+L(m)+L(e_a)+L(e_m)=L(z-x).
\]

This attributes each part under the same fixed linear functional. Substituting the real unit-scale readout \(L(h)=\langle (w_y\odot\gamma)/\sigma_0,h\rangle\) makes it the stock-scale correct-answer logit term. The identity uses one supplied answer token and one host at a time.

At consecutive block cuts the right-hand terms telescope. If the edited and stock paths start with the same hidden row at that token, their difference is exactly the readout of the terminal row difference. The signed secant uses the two matched paths divided by \(2t\). Contiguous group reporting and differences between doses can be formed after the paired sums.

The measurement verifies the observed merge operations and exact initial and terminal target rows separately. Causal component necessity, natural softmax likelihood and actual numerical error all require their own measurements or assumptions. [Registered computation checks](../PROSPECT.md)

Lean 4.23.0 with Mathlib v4.23.0 checks four statements with warnings treated as errors. The recorded axioms are propositional extensionality, classical choice and quotient soundness.

    sh check.sh /path/to/mathlib /path/to/lean
