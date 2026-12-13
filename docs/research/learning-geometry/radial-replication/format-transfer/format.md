# When byte counts change the answer

Imagine a decoder correction that saves 12 bits on the native document and 10 bits after whitespace normalization. The native version has 120 scored bytes and the normalized version has 80. The correction saves two more bits on the native rendering. Yet it saves 0.100 bits per native byte and 0.125 bits per normalized byte. Both results make sense. One measures the change in **total savings on paired content** and the other compares **savings per byte in each representation**.

## The registered interaction

For a fixed rendering, subtract the adjusted decoder's total negative log likelihood from the baseline's and divide by $\log 2$ to convert nats to bits. Denote these savings by $X$ for native and $Y$ for normalized. Denote the corresponding scored byte counts by $N,M>0$. Use the same documents and weights on both sides, excluding the shared first token from both byte counts.

The primary interaction is $(X-Y)/N$. Expressing that difference per normalized byte instead gives $(X-Y)/M$, which scales the first answer by $N/M$ and always preserves its sign. In the example the two values are $1/60$ and $1/40$. A positive answer means the correction saved more bits on the native version of the paired text.

Subtracting the two separately normalized rates gives a different quantity.

$$
\frac{X}{N}-\frac{Y}{M}
= \frac{X-Y}{N}-\frac{Y(N-M)}{NM}.
$$

If normalization shortens the text and the correction helps on that rendering, the second term pulls the rate difference down. A positive registered interaction becomes a negative rate difference exactly when $Y<X$ and $XM<YN$. In the example the rate difference is $-1/40$.

For each resample, sum the savings and byte counts before dividing. This weights individual interactions by their native byte counts and resampling multiplicities. Changing to a common normalized byte denominator preserves the sign in each paired draw. The scale factor can change across draws, so intervals should be recomputed from the paired sums.

[Format.lean](Format.lean) and its [Lean 4.23.0 audit](format.log) verify twelve algebraic statements, including the reversal, worked example and weighted ratio identity. These are identities for fixed scores. They do not establish a measured effect, semantic equivalence, bootstrap coverage or an isolated cause. Rendering can change token boundaries, conditioning histories and the number of predicted tokens.
