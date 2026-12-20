# Can a vocabulary bias repair a frozen reader?

**A bias can correct what the model gets wrong on average. It cannot give the same word a different correction in each context.** A global temperature can also stretch all log odds by the same factor. We can test exactly whether these two freedoms suffice to reproduce another model.

Suppose the reference reader gives “rain” versus “sun” log odds of +1 and −1 on two equally weighted contexts. The second reader gives +3 and +1. Subtracting two from its log odds repairs both. If it gives +3 and +3, subtracting three fixes the mean but leaves zero in both contexts. No common rescaling can recover the contrast.

## The best offset for a given scale

Take real logits $Z$ for the reference and $A$ for the reader, finite contexts $i$ with positive weights $w_i$ summing to one, and a nonempty finite vocabulary. The edit produces $t A_{iv}+b_v$ with inverse temperature $t>0$. Matching softmax probabilities means matching all pairwise log odds. These are exactly the logit differences within a row.

Let $D=Z-tA$, $m_v=\sum_i w_iD_{iv}$, and write $\Delta_{uv}D_i=D_{iu}-D_{iv}$. The total squared error in ordered pairs of log odds is

$$
\begin{aligned}
S(t,b)&=\sum_{i,u,v} w_i(\Delta_{uv}D_i-\Delta_{uv}b)^2 \\
&=\underbrace{\sum_{i,u,v} w_i(\Delta_{uv}D_i-\Delta_{uv}m)^2}_{H(t)}
+\sum_{u,v}(\Delta_{uv}m-\Delta_{uv}b)^2 .
\end{aligned}
$$

The cross term vanishes by centering. The best offset is $m$ up to adding a constant to every token. Exact repair is possible at this scale precisely when $H(t)=0$.

## The best scale

Define $R(X)$ by subtracting each token’s weighted context mean and then each row’s vocabulary mean. For $n$ vocabulary entries,

$$H(t)=2n\sum_{i,v}w_i\left(R(Z)_{iv}-tR(A)_{iv}\right)^2=P-2tJ+t^2Q.$$

This form costs linear time in vocabulary size. $P$ and $Q$ measure centered variation and $J$ measures alignment, all using the same weights and factor $2n$.

* If $Q>0$, the unrestricted best scale is $J/Q$ with residual $P-J^2/Q$. Exact recovery with a positive scale requires and suffices that this scale is positive and the residual is zero.
* If $Q>0$ and $J\le 0$, every positive scale is worse than the boundary $t=0$, which is excluded.
* If $Q=0$, all scales have the same residual $P$.

## What this means for a vocabulary matrix

Freeze the same hidden vectors $h_i$ before the final learned normalization gain and shift, after standardization. Fold those two learned vectors into affine heads $Wh_i+c$ and $Uh_i+d$. One optimal offset is $c-td+(W-tU)\bar h$. Exact recovery at fixed $t$ holds precisely when

$$[(W_u-W_v)-t(U_u-U_v)]\cdot(h_i-h_0)=0$$

for every context and token pair, using any reference context $0$. Only directions explored by the hidden vectors matter. This also explains why parameter distance alone can mislead.

These are finite identities about **matching a reader**. They require no labels. A positive residual rules out exact reproduction on the given contexts. It gives no sign for a change in next-token loss and no guarantee on fresh text. Optimize and evaluate likelihood separately.

## Verification

[Odds](Odds.lean) proves the softmax equivalence. [Offset](Offset.lean) proves the bias decomposition, [Temperature](Temperature.lean) the scalar optimum including boundary cases, [Rows](Rows.lean) the efficient reduction, and [Projection](Projection.lean) the fixed-state matrix criterion. The worked example illustrates the general results.

Use Lean 4.23.0 with Mathlib v4.23.0 and its built dependencies on LEAN_PATH. Run `bash proof.sh` in this folder or under a compatible Lake environment. LEAN_BIN can name a specific executable. The script recompiles all five sources with warnings treated as errors, matches the 42 source theorem names against the axiom reports from the new build, and permits only propext, Classical.choice and Quot.sound. See the [verified replay](audit.log).
