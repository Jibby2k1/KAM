# What does the fraction of attention on older text mean?

Consider a single head at a single prediction. The ordinary local attention has 97 keys, including the beginning-of-sequence marker. The additional bank has N earlier keys. If we simply add many older keys, they can receive a large total share just by being numerous. This experiment gives every older logit the same offset

$$
b = \log\frac{97}{15N}.
$$

Let L be the mean of the exponentiated original scores on local keys and O the corresponding mean on older keys. The total shifted weight on older keys is $N O e^b=97 O/15$. The older fraction of the softmax is therefore

$$
a=\frac{97 O/15}{97L+97 O/15}=\frac{O}{15L+O}.
$$

Equal mean weights give $a=1/16$. A larger mean on older keys pushes the fraction above 1/16. This choice adjusts for the number of keys while allowing the model to allocate more or less attention. The means can change when the bank changes.

## Two ways to change a head

Let V be a coordinate of the local value average, with weights normalized over the local keys alone. Define U similarly over the older keys. The complete output coordinate is

$$
R(a,V,U) = (1-a)V+aU.
$$

Blocking older keys changes this coordinate by $R-V=a(U-V)$. Large attention can have very little effect if the two value averages are similar. A small fraction can matter when the difference is large.

In the experiment the first three layers isolate the local segment from the older segment. Exchanging the order of the older inputs therefore leaves V and the local query fixed for the same trained model. Let the new older fraction and value average be $a'$ and $U'$. Then

$$
R(a,V,U)-R(a',V,U') =
(a-a')\left(\frac{U+U'}{2}-V\right)+
\frac{a+a'}2(U-U').
$$

The first term measures changes in allocation. The second measures changes in what gets read. When the fractions are equal and positive, the output still changes precisely when the older value averages differ.

## A necessary distinction about the permutation

Permuting completed key–value pairs together preserves the score normalizer and weighted sum for a fixed query. Such a permutation would be an ineffective control here. We permute input token identities at fixed positions before the older states are computed. Their positions and causal neighborhoods then change relative to those identities. The resulting comparison measures sensitivity to this specific disruption, including its effect on local plausibility. It cannot distinguish syntax, semantic order, tokenization artifacts and other kinds of sequence structure.

The formulas describe one pre-projection head coordinate. Output projections, the residual stream, normalization and later operations can attenuate or amplify the effect. Changes in a head need not translate to lower next-token loss.

[Lean source](AccessBank.lean) · [Compiler and axiom audit](AccessBank.audit)

Lean 4.23.0 with the matching Mathlib release checked eleven statements with warnings treated as errors. The audit lists only standard axioms. The formal results cover the scalar identities, positivity and the invariance of a finite sum under joint permutation of completed scores and values. They make no empirical assumption about what the trained heads learn.
