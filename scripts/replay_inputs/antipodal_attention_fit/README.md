# E688 · Best dot-product fit on fixed antipodal keys

Fix the four keys $+e_1,-e_1,+e_2,-e_2$. A positive target row $p$ sums to one. A plain dot row with an independently chosen effective query $(w_1,w_2)$ has logits $(w_1,-w_1,w_2,-w_2)$ and a shared normalizer. Its positive probability pairs have the same product. Conversely, a positive normalized row with equal pair products has exactly this form. Take $w_i=(\log q_{i+}-\log q_{i-})/2$. The common pair product gives the same additive log normalizer for every axis. Lean proves this equivalence and proves uniqueness of the query.

## Exact optimizer

Let $a=p_{x+}-p_{x-}$ and $b=p_{y+}-p_{y-}$. Positivity gives $|a|+|b|<1$. Matching the signed means fixes the masses in each pair up to the x-block mass $s$. Equating the pair products solves for $s$ linearly after the squares cancel:

$$
s=\frac{1+a^2-b^2}{2},\qquad
q_{x\pm}=\frac{s\pm a}{2},\qquad
q_{y\pm}=\frac{1-s\pm b}{2}.
$$

In particular $s-|a|=((1-|a|)^2-b^2)/2>0$. The corresponding y-block inequality gives strict positivity of all four atoms.

For every plain competitor $r$, the difference of the two dot log rows is a shared constant plus a linear function of the signed axis. The constant cancels against equal total mass and the linear term cancels against the matched moments. Thus

$$
D(p\|r)=D(p\|q)+D(q\|r).
$$

The elementary inequality $\log t\le t-1$, strict away from $t=1$, gives the unique forward-KL minimizer. The minimum is zero exactly when the target pair products agree. This is the classical exponential-family moment projection identity specialized to fixed antipodal attention. [Csiszár, *I-Divergence Geometry of Probability Distributions and Minimization Problems*](https://doi.org/10.1214/aop/1176996454)

For any nonempty finite set of antipodal axes, put $d_i=p_{i+}-p_{i-}$. The unique positive common pair product $c$ solves

$$
\sum_i\sqrt{d_i^2+4c}=1.
$$

The left-hand side is continuous, strictly increasing on $c\ge0$, and equals $\sum_i|d_i|<1$ at zero. The normalized solution is $q_{i\pm}=(\sqrt{d_i^2+4c}\pm d_i)/2$. Lean checks existence and uniqueness of this scalar closure and the same exact forward-KL minimization. The query is again analytic once the scalar closure is solved.

## Exact anisotropic witness

On E687's registered exact score example, use the same three unit queries, four unit keys and metric $\operatorname{diag}(1,2)$. The radial key energies differ, so each target row has log pair-product ratio $\log(p_{x+}p_{x-}/p_{y+}p_{y-})=1$. Each row therefore incurs a strictly positive irreducible loss on the fixed antipodal keys. Here the baseline uses the metric's unmodified linear part on the original exact queries. The comparison allows each query to be refit independently. It uses the exact score convention of the witness.

| Three exact target rows | Summed forward KL, nats |
| --- | ---: |
| Unmodified linear-part scores | [0.0786616714188, 0.0786616714189] |
| Optimal independent queries on the fixed keys | [0.0417894581804, 0.0417894581805] |
| Reduction under query refitting | [0.0368722132383, 0.0368722132384] |

The independent rational fixture encloses exponential and logarithm evaluations with directed rational series bounds. All three complete candidate orders and all ties agree with the target at the fixed-key optimum. It also checks 495 rational four-cell targets, an exact three-axis example and 36 general-axis closure brackets.

E687 allows both queries and keys to be re-embedded and studies the exact width of a joint probability table. E688 holds every key fixed and optimizes each query separately. Its optimum gives a lower bound on KL for any further restrictions on those same query weights. It does not measure achievable KL if the key vectors or key biases can change, and does not imply a training, language-model, or accuracy improvement.

## Replay

Use Lean 4.23.0 with built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. The independent fixture uses only the Python 3.11 standard library.

    ./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3.11

The checker verifies each source digest, audits every public Lean theorem with warnings as errors and reproduces the exact fixture receipt byte for byte.
