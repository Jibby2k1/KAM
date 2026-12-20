# Can a collection of errors improve the next prediction?

Two readers can make exactly the same collection of mistakes. The useful difference is **which contexts receive which mistakes**. To test that, keep the errors and change the pairing.

## A controlled example

A reader gives four tokens probabilities 0.30, 0.20, 0.15 and 0.35. The first two form the proposed set. Its probability is ½. There are two test contexts. The first produces token one, the second token three. Each has four matching observations from elsewhere. The first four have membership errors +½ and the others −½. Sum the matching errors and divide by ¼ plus the four Bernoulli variances. This gives proposed logit changes +1.6 and −1.6. Now exchange the two sets of errors, retaining every individual value.

| Assignment | Average Gaussian similarity of all error pairs | Signed moment | Categorical saving at unit scale |
|---|---:|---:|---:|
| Matching | 0.803265 | +0.8 | +0.509246 nats |
| Exchanged | 0.803265 | −0.8 | −1.090754 nats |

The error distribution and pair score cannot distinguish the assignments. Using the exchanged suggestions at **any positive scale** hurts on this table. This is a constructed example. [Calculation](check.py) · [Numerical checks](example.log)

## What the proof isolates

Take any finite vocabulary with a strictly positive distribution $p$. A proposed subset $S$ can change across contexts. Assume its total probability $q$ lies strictly between zero and one, represented by $q=σ(z)$. An edit of size $d$ multiplies probabilities inside by $e^d$ and renormalizes the entire distribution. This is the unique edit with mass $σ(z+d)$ that retains each conditional distribution. Thus the exact saving on observed token $y$, with $H=1[y∈S]$, is

$$\log(p'_y/p_y) = H d - \log(1-q+qe^d).$$

This handles both increases and decreases. Duplicated proposals count once when computing membership. Inactive positions receive zero change outside this calculation. PC82 had handled a specific increase chosen to match interpolation with equal votes. [SetMass](SetMass.lean) · [Controls](Controls.lean)

For any fixed direction $h$, step $t$ and nonnegative weights $w$, put $d_j=t h_j$, $M=\sum_j w_j(H_j-q_j)h_j$ and $B=\sum_j w_j h_j^2$. PC80's binary results now apply directly to the change in **categorical** loss. The saving is $tM$ minus the sum of weighted forward binary KL terms. It lies between $tM-t^2B/8$ and $tM$. Some strictly positive scale helps exactly when $M>0$. A fixed positive step helps if $M>tB/8$. A larger step can overshoot. If $M≤0$ and $B>0$, every positive step costs loss. Within a finite partition, every group-constant edit fails to improve precisely when every group's weighted hit total equals its predicted total. [Witness](Witness.lean)

## A transfer test

With finite features, the training residual vector in feature space is $a=\sum_i u_i e_i φ(x_i)$. Use the inner product $h_j=φ(x'_j)^T a$ at evaluation. The moment is exactly the inner product between $a$ and its evaluation counterpart. The algebra does not assume that this alignment persists across samples.

For a general matrix $X$ mapping source errors $e$ to evaluation edits, write $v_j=\sum_i X_{ji}e_i$, $h_j=\mathrm{clip}(v_j,-2,2)$ and $c_j=h_j/v_j$ when $v_j≠0$, otherwise $c_j=1$. Then $0<c_j≤1$ and

$$M=\sum_i e_i\left(\sum_j w_j(H_j-q_j)c_j X_{ji}\right).$$

The matrix can incorporate an address exclusion and a positive row denominator. No positive-definiteness condition is needed. The clipping factors must be recomputed after a permutation. Every unweighted sum of a function of one error or of all ordered error pairs is permutation invariant, including a Gaussian pair potential. Those invariances do not guarantee an unchanged correction.

The criterion uses the evaluation labels for interpretation. They cannot be used to fit the edit, select the scale, or predict transfer in advance. These identities concern frozen tables. No generalization, optimizer behavior, entropy estimate for hidden states, or architecture advantage follows.

## Verification

From this folder use `bash proof.sh` with Lean 4.23.0 and compiled Mathlib v4.23.0 on LEAN_PATH. Set PC80 to a folder containing the four [hash-locked dependencies](BASE.sha) if the earlier study is elsewhere. The four files in the [existing public derivation](https://github.com/Jibby2k1/KAM/tree/1e872aa567e26ccd0b62e2f05527232f3be4e4ff/docs/research/learning-geometry/votes/moments) have matching hashes. The runner rebuilds the inputs in a fresh directory, treats warnings as errors, and checks each theorem's axiom list against the standard Lean set. [Compiler log](audit.log) · 37 new statements across three files. The numerical example runs separately with `python3 -B check.py`.
