# When do sources agree on what a forecast missed?

Each observation contributes an arrow $w_i r_i\phi_i$. With nonnegative weights and observed-minus-predicted residuals, an overshoot flips the feature arrow. A source contributes the sum of its arrows. Two sources agree when their sums point in similar directions. Opposite arrows can give a negative cross-source score, even in the population.

## Exact finite calculation

Take arbitrary real weights $w_i$, scalar residuals $r_i$, fixed vectors $\phi_i$ of finite dimension, source labels $s_i$, and kernel $k_{ij}=\phi_i^\top\phi_j$. Write $m=\sum_i w_i r_i\phi_i$ and $m_c=\sum_{i:s_i=c}w_i r_i\phi_i$.

Expanding a squared norm counts every ordered pair, including self-pairs. This gives the full Gram quadratic $G=\sum_{ij}w_iw_jr_ir_j k_{ij}=\|m\|^2\ge0$. Every pair from one source occurs exactly once among the within-source expansions. Subtracting them gives

$$
C=\sum_{s_i\ne s_j}w_i w_j r_i r_j k_{ij}
 =\sum_f\left(m_f^2-\sum_c m_{cf}^2\right).
$$

The same calculation with constant residual and feature one gives the retained pair weight

$$D=\left(\sum_i w_i\right)^2-\sum_c\left(\sum_{i:s_i=c}w_i\right)^2.$$

Report $C/D$ only for $D>0$. Nonnegative weights and two positive rows in different sources suffice. The comparison $C\le G$ concerns raw numerators.

**Smallest example.** Give two sources one row each, weight $1/2$, constant feature one and residuals $+1/2,-1/2$. Their arrows are $+1/4,-1/4$. The full score is zero. Each retained ordered pair contributes $-1/16$, so $C=-1/8$, $D=1/2$, and $C/D=-1/4$.

## What does the average estimate?

Use a fixed forecast and feature map. For a fresh draw $X$ from a finite law $P$, put $\mu_P=\mathbb E_P[r(X)\phi(X)]$. For independent $X\sim P$ and $Y\sim Q$, multiplying expectations coordinate by coordinate gives

$$
\mathbb E[r(X) r(Y) k(X,Y)]=\mu_P^\top\mu_Q
=\tfrac12\left(\|\mu_P\|^2+\|\mu_Q\|^2-\|\mu_P-\mu_Q\|^2\right).
$$

For general laws the pair identity follows on paper under finite absolute first moments of each residual-feature product. Independence factors the absolute moment of each cross product, and the sum over features is finite. Lean checks the finite-law case.

With fixed nonnegative weights and source labels, suppose each retained pair has product law $P_{s_i}\otimes P_{s_j}$. Linearity gives the expected normalized score as the same weighted average of source dot products. Dependence within a source is unrestricted. A common moment vector across the sources suffices for the expectation to equal its squared norm. A shared draw law is one way to satisfy this.

Filtering can change the target. Draw twice independently and uniformly from the two rows above. The unfiltered expectation is zero. The probability of distinct sources is $1/2$. Conditioning on that event gives expectation $-1/4$. This calculation concerns one conditional pair. A sample average with a random denominator needs a separate argument.

## What zero tells us

Under the common law, zero energy means every linear combination of the measured features has zero residual alignment. For one indicator per positive-mass context, the energy equals

$$\sum_c P(c)^2\,\mathbb E[r\mid c]^2.$$

Thus rare contexts receive squared mass weighting. In this complete indicator case zero is equivalent to vanishing conditional mean residual in every context. A smaller feature set can miss structure outside its span. These formulas alone establish neither independence nor improved predictive loss. The expectation arguments require fixed maps on fresh observations. They supply no justification for choosing features on the scored samples.

## Verify

The algebra holds for every finite table. Population proofs use exact finite probability laws. With Lean 4.23.0 and matching Mathlib available on the local Lean search path, run `bash proof.sh`. The script checks all 27 theorem names and axiom lists with warnings treated as errors. It compiles inside a temporary subdirectory and cleans it on exit.

- [Gram](Gram.lean) and [Blocked](Blocked.lean) prove the table identities, positive denominator condition and negative example.
- [Population](Population.lean) and [Design](Design.lean) prove the independent-pair and common-law results.
- [Heterogeneity](Heterogeneity.lean) and [Sources](Sources.lean) cover different laws, filtering and common moments.
- [Context](Context.lean) proves the indicator result. The [audit](audit.log) records every theorem.
