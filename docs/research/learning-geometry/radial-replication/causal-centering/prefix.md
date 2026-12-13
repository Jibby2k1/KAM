# What is the cost of using only the past?

Suppose the state readout H raises the rare-group log odds over the odds-only predictor A by 3, 5 and 4 on successive predictions. The document average is 4. Subtracting it gives the offline shifts −1, 1 and 0. The causal correction starts at zero. At the second position it subtracts 3 from 5. At the third it subtracts the mean of 3 and 5 from 4. The causal shifts are 0, 2 and 0.

Both methods remove an arbitrary additive constant. But the causal shifts need not sum to zero. In this example the sum of squared shifts is 4 online and 2 offline. This factor of two is the largest possible.

## One state variable and a count

Use zero-based indexing. Let $x_i$ be the current difference in log odds H minus A, and $m_i$ the mean of the $i$ earlier differences in this document. The running correction is $c_0=0$ and $c_i=x_i-m_i$ for $i>0$. Start with $m_0=0$ and update after choosing the correction.

$$
m_{i+1}=m_i+\frac{x_i-m_i}{i+1}.
$$

Thus $m_1=x_0$ even though the first correction is zero. The state resets at document boundaries. The formula is causal provided both inputs to the difference are available before seeing the target. Translating every $x_i$ by the same amount translates every nonempty mean by that amount, leaving each correction unchanged.

## An exact energy identity

For a document with $n$ predictions define $V_n=\sum_{i<n}(x_i-m_n)^2$ and $E_n=\sum_{i<n}c_i^2$. Expanding around the running mean gives

$$
V_{i+1}-V_i=\frac{i}{i+1}c_i^2,\qquad
E_n-V_n=\sum_{i<n}\frac{c_i^2}{i+1}.
$$

For each nonzero index the weight $i/(i+1)$ lies between one half and one. Hence $V_n\le E_n\le 2V_n$. The price in squared shift is concentrated on early deviations, where the weight on the excess is largest. The bound includes constant documents and single predictions, where both energies vanish.

For a second sequence $z$ with prior-mean deviations $d_i$ and document mean $\bar z$, the same calculation applied to $x+z$ yields

$$
\sum_{i<n}(x_i-m_n)(z_i-\bar z)=\sum_{i<n}\frac{i}{i+1}c_i d_i.
$$

Taking $z$ to be the observed rare-event indicator minus A's predicted probability gives an offline identity for within-document alignment. The actual causal predictor never needs this label-derived sequence. Its realized alignment uses $c_i z_i$, a different quantity.

[Prefix.lean](Prefix.lean) proves the running update, causality, translation invariance, exact energy and cross-term identities, and sharp factor of two for finite real sequences. The [Lean 4.23.0 audit](prefix.log) checks 12 statements with warnings treated as errors. Squared shift is a geometric quantity. The theorem leaves the sign of predictive gains and the performance of the delayed control to measurement.
