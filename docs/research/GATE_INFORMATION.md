# How much can a token reveal about a gate?

Consider one frozen prefix. The gate chooses a latent component $C$ with probability $g=\sigma(t)$, then generates a word $Y$ from the corresponding component. Denote the two normalized word distributions by $L$ and $U$. The [matched fit](GATE_FIT.md) specifies each pair. They produce

$$
q_i=(1-g)L_i+gU_i,\qquad r_i=P(C=1\mid Y=i)=\frac{g U_i}{q_i}.
$$

A token can be highly predictable while giving little evidence about which component supplied it. For example if $L=U$, then $r_i=g$ for every word with positive probability. Observing the token cannot teach the gate which component to favor. Disjoint components reveal the component exactly. We can measure this distinction without looking at the next token by summing over each gate's own predictive distribution.

## Curvature, information and uncertainty

With the component distributions frozen, the score $\partial_t \log q_i=r_i-g$. Consequently the observed-token Fisher information for the scalar final logit is the variance of the posterior component probability under $q$. By total variance it equals

$$
F=\sum_i q_i(r_i-g)^2=g(1-g)-\sum_i q_i r_i(1-r_i).
$$

If we observed the latent choice itself, the information would be $V=g(1-g)$. The gap $V-F$ is the expected conditional variance left after seeing the word. Using the binary entropy $H$ with natural logarithms,

$$
I(C;Y) = H(g)-\sum_i q_i H(r_i)
        =(1-g)D(L\Vert q)+gD(U\Vert q).
$$

The per-token negative log likelihood has second derivative $V-r_i(1-r_i)$ in this scalar logit. A particular observation can therefore have negative curvature even though the expectation of this curvature equals $F\ge 0$. The routine reports $\sum_i q_i\mathbf{1}\{r_i(1-r_i)>V\}$. A large probability alone says little about the magnitude of that curvature.

These quantities measure sensitivity at the frozen final logit, conditional on each arm's own output model. They do not estimate information about ground truth, establish a training advantage, or predict held performance by themselves. Changing the gate changes both $V$ and the component posterior. For parameter-space curvature one must also account for the feature design, calibration strength, clipping and, for empirical risk, the true token distribution. Compare these measurements with held log loss separately. For a descriptive normalized comparison, aggregate $F$ and $V$ over the same valid prefixes before taking their ratio.

## Checks and conventions

For free selection, the two components have disjoint support. Then $F=V$, $I(C;Y)=H(g)$ and negative curvature has probability zero.

For the lower-bound gate, set $m=b+(1-b)g$ where $b$ is native remembered mass. The posterior equals $u=g/m$ throughout memory and zero outside. Hence

$$
F=\frac{g^2(1-m)}{m},\qquad I(C;Y)=H(g)-mH(u),\qquad
P(\ell''<0)=m\,\mathbf{1}\{u(1-u)>V\}.
$$

The routine checks these formulas against a sum over the remembered token types and the shared zero posterior off support. It uses the scalar expression for the lower-bound probability and only compares the numerical indicator sums away from roundoff ties within $10^{-13}$. It also checks posterior means, total variance, normalization and feasibility of the closest projection of the fitted free reader. Ineligible prefixes keep the [forecast fallbacks](GATE_FIT.md) and receive zero diagnostic entries. Exclude them from diagnostic denominators.

## Reproduction

The [generated CPU tests](gate_example/README.md) use normalized laws on 170 eligible prefixes and four deterministic support cases. They check derivatives by summing over the vocabulary, the component KL expression, normalization and the projection. No observed word enters those calculations. Separately sampled labels test agreement with the implementation used for scoring. The largest local arithmetic discrepancy was below $10^{-15}$.

[Matched results and units](MATCHED_GATES.md) · [Try the two-word example](https://www.raulv.dev/KAM/overlap.html) · [Fisher identity in Lean](MixtureCurvature.lean)
