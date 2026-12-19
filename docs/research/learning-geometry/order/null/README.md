# Removing self-pairs changes the baseline

In one stratum of $n\ge2$ rows, suppose the vectors $x_i$ sum to zero in every coordinate. For a uniform ordered pair of **distinct** donor rows $U,V$,

$$
\mathbb E\langle x_U,x_V\rangle
= -C(x),\qquad
C(x)=\frac{\sum_i\|x_i\|^2}{n(n-1)}.
$$

The sum of all pair similarities is $\|\sum_i x_i\|^2=0$. Removing the diagonal subtracts exactly the total squared norm. The remaining mean is strictly negative whenever some residual is nonzero. Independent draws with replacement instead give the dot product of the means, zero here.

## Fixed masks and weights

Write $T_W(x)=\sum_{i\ne j}w_{ij}\langle x_i,x_j\rangle$ and $M=\sum_{i\ne j}w_{ij}$. Weights may be signed or asymmetric. Set ineligible recipient pairs to zero, for example rows from the same host. Under one uniform permutation of **all** rows in the stratum, each distinct pair maps uniformly to two distinct donor indices. Linearity gives $\mathbb E T_W(x_\pi)=-M C(x)$. No independence of pairs is required. The corrected score is $T_W+M C(x)$. If dividing by fixed nonzero $M$, add $C(x)$ to the normalized score.

If vectors were centered elsewhere, their current mean $\bar x$ can be nonzero. The null becomes $M(\|\bar x\|^2-C(x-\bar x))$. Use the actual mean in the shuffled stratum.

## Labels or residuals?

Shuffling labels $Y$ while keeping row forecasts $p_i$ fixed produces $Y_{\pi i}-p_i=(Y_{\pi i}-\bar Y)+d_i$ with $d_i=\bar Y-p_i$. The expectation is

$$
\mathbb E T_W(Y_\pi-p)=T_W(d)-M C(Y-\bar Y).
$$

Subtract this whole expression. If residuals are then centered by their sample mean, the fixed part becomes $d_i=\bar p-p_i$. Row-dependent forecasts can leave a fixed pattern after shuffling. The null for shuffling complete residuals uses the previous section instead.

## Scope

These are exact permutation means for fixed weights and masks. They provide no sampling interval or evidence of independence. Exchangeability of rows under a scientific null is an additional assumption. Requiring distinct donor groups, permuting entire hosts, or refitting weights with the shuffled labels changes the randomization. For two independently drawn donor pools, the checked product-of-means formula applies. Masking can break positive semidefiniteness. This score alone has no entropy interpretation.

## Check

* [Distinct.lean](Distinct.lean) covers ordered distinct pairs, centering and independent pools. [Shuffle.lean](Shuffle.lean) derives the uniform pair law by reindexing permutations. [Contrast.lean](Contrast.lean) proves strict negativity, the weighted correction, the fixed-offset and label-only results, and the zero-mean contrast.
* Run **bash proof.sh** with Lean 4.23.0 and built Mathlib v4.23.0 on LEAN_PATH. The checker verifies 32 theorem names and their axiom reports with warnings as errors. It permits only propext, Classical.choice and Quot.sound.
* Run **python3 check.py** for an exact rational example with four rows, two labels and a fixed cross-group mask. Over all 24 permutations, the distinct residual pair mean is $-13/96$. With $M=8$, the raw residual-shuffle mean is $-13/12$ and the label-shuffle mean is $-49/48$. Both corrected means vanish exactly.
