# Can entropy pick the better memory?

[Interactive lesson](https://www.raulv.dev/KAM/width.html) · [Scores](checks.csv) · [Numerical check](verify.py) · [Lean proof](Slope.lean)

**One change in the width of a Gaussian kernel can reverse which memory looks better.** In this four-case example, neither memory changes a single prediction as the width moves. One saves 0.24436 nats per forecast and the other saves 0.17791. The comparison tells us when a measure of similarity can stand in for a measure of useful prediction.

![Two paired forecasts per rule. At broad width the even pairing has lower conditional matrix entropy. At narrow width the split pairing has lower entropy. The even pairing gives greater mean log gain at both widths.](width.svg)

The horizontal axis moves from broad to narrow as precision increases. The [lesson slider](https://www.raulv.dev/KAM/width.html#width) uses width itself, so its direction is reversed.

## Four forecasts, two ways to pair them

All four true answers are “yes”. A forecast assigns probability $1-x$ to “yes” and $x$ to “no”. Its error vector, the observed one-hot answer minus the forecast, is $r=(x,-x)$. The four missed probabilities are $x=(0.1,0.4,0.4,0.7)$.

Each memory pairs a forecast with another forecast and adds the partner’s error vector to its logits. **Even** pairs A with B and C with D. **Split** pairs A with D and B with C. The odds for “yes” multiply by $\exp(2x_j)$ when case $i$ borrows from $j$. Dividing the new “yes” probability by the original and taking a natural logarithm gives the log gain

$$
g_{ij}=-\log(1-x_i+x_i\exp(-2x_j)).
$$

| Case | Original probability of “yes” | Even | Split |
| --- | ---: | ---: | ---: |
| A | 0.90 | 0.95245 | 0.97333 |
| B | 0.60 | 0.64691 | 0.76950 |
| C | 0.60 | 0.85881 | 0.76950 |
| D | 0.30 | 0.48818 | 0.34360 |
| **Mean log gain in nats** | **0** | **0.24436** | **0.17791** |

Each pairing leads on two cases. The large improvement on D helps Even win on average. This prediction calculation contains no kernel width. The partner answers are known by construction.

## What the entropy measures

[Erdoğmuş and Príncipe’s work on error entropy](https://www1.ece.neu.edu/~erdogmus/publications/J005_MEEvsMSE.pdf) asks what the distribution of prediction errors reveals. Here we use the [matrix approach of Sánchez Giraldo and Príncipe](https://arxiv.org/abs/1301.3551) to ask a conditional question. **When two states are linked, how similar are their errors?** We use a finite order-two matrix entropy. This differs from the Shannon entropy of a token forecast or the entropy of votes over retrieved examples.

Let $K$ be a symmetric positive semidefinite kernel with unit diagonal on $n>0$ states. For precision $t=1/\sigma^2$ define the error kernel $L_{ij}(t)=\exp(-t\,d_{ij}^2/2)$, with $d_{ij}^2=\lVert r_i-r_j\rVert^2$. At $t=0$ all entries of $L$ equal one. Use $S_2(M)=-\log\operatorname{tr}(M^2)$ on a positive semidefinite matrix of trace one. Here $\circ$ means entrywise multiplication.

$$
H_K(t)=S_2((K\circ L(t))/n)-S_2(K/n).
$$

Both arguments have trace one. For a symmetric matrix, the trace of its square is the sum of the squares of its entries. Substituting and canceling the factors of $1/n^2$ gives

$$
H_K(t)=-\log\sum_{ij} W_{ij}\exp(-t\,d_{ij}^2),
\qquad W_{ij}=\frac{K_{ij}^2}{\sum_{a,b}K_{ab}^2}.
$$

The negative log rewards high average overlap. Each pairing has a symmetric permutation matrix $P$ that swaps its two partners in each pair. Take $K=I+P/2$. The two blocks each have eigenvalues $1.5$ and $0.5$. The sum of squared entries is $4+4/4=5$. Each diagonal entry of $W$ is $1/5$ and each directed partner entry is $1/20$. Both rules have the same weight distribution, row totals, column totals and self weights.

## Why the ranking reverses

The squared distance is $2(x_i-x_j)^2$. Even gives two distances squared of $0.18$. Split gives $0$ and $0.72$. Let $k=\exp(-0.18t)$. Each moderate gap earns overlap $k$, the perfect match earns 1 and the large gap earns $k^4$. With 80% of the weight fixed on self pairs, the two conditional scores reduce to

$$
H_{\rm even}=-\log\frac{4+k}{5},
\qquad H_{\rm split}=-\log\frac{4+(1+k^4)/2}{5}.
$$

| Width $\sigma$ | Moderate overlap $k$ | Even entropy (nats) | Split entropy (nats) | Lower score |
| ---: | ---: | ---: | ---: | --- |
| 1.161033 | 0.875000 | 0.02532 | 0.04226 | Even |
| 0.543492 | 0.543689 | 0.09570 | 0.09570 | Tie |
| 0.360337 | 0.250000 | 0.16252 | 0.10493 | Split |

Values are rounded. Equality requires $k^4-2k+1=(k-1)(k^3+k^2+k-1)=0$. The cubic increases strictly from $-1$ to $2$ on $[0,1]$. Its unique interior root gives the only finite positive crossing, $\sigma\approx0.5434916995$. The second equality at $k=1$ is the infinite-width limit. As the kernel narrows, the exact match keeps its full weight while both moderate matches lose credit.

## Where alignment enters

At zero precision the overlap average is one. Differentiating the negative log there gives $H_K'(0)=\sum_{ij} W_{ij}d_{ij}^2$. Compare two normalized squared-weight matrices $U$ and $W$ with **matching row totals and matching column totals**. In the expansion of each squared distance, both squared-norm sums cancel in the difference. If $A(W)=\sum_{ij} W_{ij}\langle r_i,r_j\rangle$, then

$$
H_U'(0)-H_W'(0)=-2[A(U)-A(W)].
$$

Here the subscripts denote the weights in the reduced expression. Each row and column sums to $1/4$. For Even minus Split we obtain $0.036-0.072=-2(0.392-0.374)$. **All four errors point in the same direction.** The alignment difference comes entirely from which vector lengths are paired.

There is a local prediction interpretation. Write $m_i=\sum_j W_{ij}$. Draw query $i$ with probability $m_i$ and propose a logit change $a\sum_j W_{ij}r_j/m_i$ on rows of positive mass. The derivative of the mean log gain at $a=0$ is $A(W)$, because each query’s log-probability gradient is its error vector. For a finite logit update, the [exact gain also charges a KL cost](../../order/correction/).

The derivative above uses all partners, including self, and an infinitesimal step. The four actual predictions used the other member of the pair alone and a unit step. Matching the number of neighbors or the row sums of ordinary attention weights does not guarantee the required squared-weight totals. Removing self pairs or unavailable donors can change those totals.

## Evidence and reproduction

* The [seven Lean statements](Slope.lean) cover the squared-distance identities, derivatives of the potential and its negative log at zero precision, cancellation with matched totals, and strict ordering of the reduced scores at $k=7/8$ and $k=1/4$. The matrix reduction, crossing derivation and prediction interpretation are written arguments.
* With Lean 4.23.0 and built Mathlib v4.23.0 on **LEAN_PATH**, run **bash proof.sh** from this directory. Alternatively run **lake env bash /path/to/proof.sh** from a configured Mathlib project. The [script](proof.sh) checks the Lean version, treats warnings as errors and audits all seven statements for the standard axioms propext, Classical.choice and Quot.sound.
* Run **python3 verify.py** with Python 3.9 or newer. The standard-library [check](verify.py) forms the actual matrix products, compares 278 entropy evaluations with the scalar formulas, verifies the exact weight totals and slope contrast, checks eight forecasts and reproduces the [score table](checks.csv). Run **python3 figure.py** to regenerate the [figure](width.svg) from the reductions and the table.

This construction bounds what a finite diagnostic can establish. It provides no estimate of population mutual information, convergence, transfer or a trained KAM advantage.
