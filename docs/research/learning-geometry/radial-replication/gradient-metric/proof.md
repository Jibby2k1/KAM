# Which logit changes count?

A two-token model gives both tokens probability 0.5. Adding one to both logits leaves the probabilities unchanged. Adding one to the first and subtracting one from the second changes the odds by a factor of $e^2$. Both steps have squared Euclidean length two. Their squared Fisher lengths are zero and one.

## Center within each context

For each calibration context $j$, let $p_j$ be its original distribution over tokens and $X_j,Y_j$ two logit changes. With nonnegative context weights $w_j$ define

$$
G(X,Y)=\sum_j w_j\left(\mathbb E_{p_j}[X_jY_j]-
\mathbb E_{p_j}[X_j]\mathbb E_{p_j}[Y_j]\right).
$$

Each term inside the parentheses is the expected product of the two centered changes. Adding a constant to either vector in any context leaves it unchanged. In particular $G(X,X)$ averages squared deviations when the weights sum to one. Each variance is nonnegative and, with positive token probabilities, vanishes exactly for a constant change across tokens.

## How much does projecting out a control remove?

When $G(Y,Y)>0$, subtract the multiple $a=G(X,Y)/G(Y,Y)$ of the control. The residual $R=X-aY$ obeys

$$
G(R,Y)=0,\qquad G(R,R)=G(X,X)-\frac{G(X,Y)^2}{G(Y,Y)}.
$$

The same coefficient applies across all calibration contexts. For a joint projection with removed component $D$ and $R=X-D$, orthogonality to $D$ suffices for $G(X,X)=G(R,R)+G(D,D)$. This accounting holds before rescaling the step.

[Fisher.lean](Fisher.lean) proves the covariance and projection identities for finite real arrays. The [audit](fisher.log) covers twelve statements. The proof assumes orthogonality for the joint split. The experiment must check the numerical projection, match actual finite KL and measure prediction changes on held windows separately.
