# What distribution is an anchored model learning?

Consider one fixed prefix and a finite vocabulary. Let q be the true next-token distribution, c the fixed count distribution and p the neural prediction. Anchored training balances two goals equally, predicting with p alone and predicting with the half mixture m(p)=(p+c)/2. All logs are natural.

$$
 J_q(p)=\tfrac12 H(q,p)+\tfrac12 H(q,m(p)).
$$

**The ideal neural prediction uniquely encodes the truth, even though its probabilities generally differ from the truth.** The decoder uses the original count distribution and the entire predicted vocabulary. Compute

$$
 u_i=\frac{p_i(p_i+c_i)}{2p_i+c_i},\qquad
 Z=\sum_i u_i,\qquad
 q_i=\frac{u_i}{Z}.
$$

Set uᵢ=0 when both inputs vanish. Equivalently, divide each positive neural probability by one plus its share of the combined probability pᵢ/(pᵢ+cᵢ), then renormalize. The correction discounts outcomes on which the network supplies most of the mixture mass.

Theorem `optimal_iff` gives both directions. For fixed c, p minimizes J for q exactly when the decoder returns q. Both the minimizing report and the compatible target are unique. The decoded support is exactly the support of p. For strictly positive p, the decoder leaves p unchanged if and only if p=c.

## Why this is the inverse

At a positive optimum the marginal benefit of extra probability must be the same across coordinates. For some t,

$$
 t q_i\left(\frac1{p_i}+\frac1{p_i+c_i}\right)=1.
$$

Rearranging gives uᵢ=tqᵢ and summing gives t=Z. For sufficiency, on positive support apply log r ≤ r−1 to the two ratios of a competitor z to p. Then

$$
 t q_i\left[\log\frac{z_i}{p_i}+\log\frac{z_i+c_i}{p_i+c_i}\right]
 \le z_i-p_i .
$$

A changed positive coordinate makes the inequality strict. At zero target mass the corresponding pᵢ is zero, and 0 ≤ zᵢ suffices. Sum over the vocabulary. The right side vanishes, and the left is 2t[J_q(p)−J_q(z)]. Competitors dropping positive target mass incur infinite loss.

The [previous forward proof](../training-reference/anchor/proof/README.md) already checks that log inequality and gives the unique normalizer t in [1/2,2/3] making these probabilities sum to one,

$$
 p_i=tq_i-\frac{c_i}{2}+\sqrt{(tq_i)^2+(c_i/2)^2}.
$$

[Link.lean](Link.lean) imports that proof. It checks the coordinate identities in both directions, normalization and the full inverse including zeros. Uniqueness of the earlier optimum rules out other reports. No derivative argument at the boundary is required.

## The normalizer measures disagreement

An additional exact identity relates the scalar to a Pearson chi-square divergence. Write b=(2p+c)/3. Then

$$
 \frac23-Z=\sum_i\frac{(p_i-c_i)^2}{9(2p_i+c_i)}
 =\frac13\chi^2(p\Vert b).
$$

The identity comes from subtracting uᵢ from (5pᵢ+cᵢ)/9 and summing. Jointly zero entries contribute zero. The largest value of Z is 2/3 when p=c. The distribution b in this identity is only a mathematical reference. The deployed mixture still assigns equal weights.

## Entropy and the cost of reblending

On covered support,

$$
 J_q(p)=H(q)+\tfrac12\left[\mathrm{KL}(q\Vert p)+\mathrm{KL}(q\Vert m(p))\right].
$$

For the ideal anchored p and decoded q with p different from q, using q for standalone prediction saves KL(q ‖ p). Feeding q back into the same half mixture **increases** mixture loss by more than that saving. The theorem `cost_of_decoding` verifies this strict inequality. Equal weights on both goals make it possible for the best combined prediction to sacrifice standalone accuracy as measured by log loss.

For example let p=(4/5,1/5) and c=(1/5,4/5). Then u=(4/9,1/6), Z=11/18 and q=(8/11,3/11). The following expected losses are under q.

| Prediction | First outcome probability | Nats per token |
|---|---:|---:|
| Neural p | 0.8000 | 0.601224 |
| Decoded q | 0.7273 | 0.585953 |
| Original half mixture | 0.5000 | 0.693147 |
| Decoded then mixed again | 0.4636 | 0.728915 |

The standalone saving is about 0.01527 nats. The reblending cost is about 0.03577. These are constructed probabilities, independent of any trained checkpoint.

## Scope and replay

The theorem concerns unrestricted probability vectors at a single prefix, with c fixed independently of the outcome given that prefix. A finite network shares parameters across contexts, can be misspecified and may not approach the optimum. Different temperature scaling, count tables, blend weights or a reference that depends on training outcomes change the interpretation. Applying the decoder to an approximate p recovers the target for which that p would be ideal. Whether that target is closer to the real distribution requires separate evaluation. Access to c is still required at decoding.

Run `sh proof.sh` with Lean and Mathlib 4.23.0 installed and the original Anchor study in place. The script compiles the dependency in a temporary directory here. [audit.log](audit.log) records the two source hashes, 21 new theorems and 27 imported checks with warnings treated as errors. Only propext, Classical.choice and Quot.sound occur. The finite KL expressions describe probabilities with covered support. The optimization theorem uses the earlier extended-real loss for unsupported competitors.
