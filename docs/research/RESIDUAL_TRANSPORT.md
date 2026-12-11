# When must a later block write into the answer direction?

A change in the answer margin can come from a changed projection or a changed normalization factor. Even a very small projection left by rounding could grow downstream. The calculation separates these explanations.

[Lean proof](ResidualTransport.lean) · [Compiler and axiom audit](ResidualTransport.audit)

## Separate the two contributions to the margin

Take the final normalization gain times the difference of the two output rows, coordinate by coordinate, as a nonzero vector $w$. Write $w=a u$ with $a=\|w\|>0$ and $u$ a unit vector. Define $N(h)=w^\top h$ and $D(h)=\sqrt{\operatorname{mean}(h^2)+\epsilon}$ with $\epsilon>0$. The bias-free ideal margin for the current value against the previous one is $M(h)=N(h)/D(h)$.

For native state $n$ and edited state $c$, first hold the native denominator fixed, then change the denominator.

$$
M(n)-M(c)
= \frac{N(n)-N(c)}{D(n)}
+ \underbrace{N(c)\left(\frac1{D(n)}-\frac1{D(c)}\right)}_{S}.
$$

In the trace these terms are `numerator_effect` and `scale_effect`. Their sum is `ideal_effect`. Reversing the order would allocate the interaction differently. A positive denominator alone cannot reverse a margin’s sign. If the measured margin drop $d$ differs from the ideal drop by at most $\rho$, then

$$
|u^\top(n-c)| \ge \frac{D(n)}{a}\left(|d-S|-\rho\right).
$$

At the final block, `final_rounding` records the signed numerical discrepancy against a double-precision reconstruction. The real-arithmetic theorem assumes a bound on the total discrepancy. The computation does not certify floating-point error bounds.

## What follows directly from the trajectory?

Count time zero just after block 24 and time eight after block 32. At the last prefix position let $x_j=u^\top(n_j-c_j)$, recorded as `signed_axis_drop`. The sign is native minus edited. If the intended edit removes its projection exactly, and $e$ is the difference between the realized edit and that ideal complement, then $x_0=-u^\top e$. Include both axis construction and casting error here.

Write a residual block as $h\mapsto h+f_j(h)$ with the earlier positions fixed. The skip cancels in the increment

$$
x_{j+1}-x_j=u^\top(f_j(n_j)-f_j(c_j)).
$$

Some increment is at least $(x_T-x_0)/T$ for $T>0$. This holds for a sequence of paired means too. It concerns a signed average and does not identify a common responsible block in every example. With **exactly** $x_0=0$ and $x_T\ne0$, the first departure from zero gives two actual inputs with equal projection whose blocks write different amounts along the axis.

## How much could leakage explain?

For each block, form $v_j=c_j+x_j u$. It has exactly the native projection while keeping the other coordinates of the edited state. Suppose the response along this one correction satisfies

$$
|u^\top(f_j(v_j)-f_j(c_j))| \le L |x_j|, \qquad L\ge0.
$$

Then at least one block has an equal-projection contrast of size

$$
|u^\top(f_j(n_j)-f_j(v_j))|
\ge
\frac{|x_T|-(1+L)^T|x_0|}{\sum_{i=0}^{T-1}(1+L)^i}.
$$

The numerator subtracts the largest amplification of the initial leakage allowed by the assumed bound. The denominator allows each newly written component to grow over the remaining blocks. A positive bound certifies that information outside the axis affects a projected write under these hypotheses.

The observed trajectory alone does not supply $L$. Selective projection removals at three depths measure later output changes. They do not bound the immediate response of every block on the required chords. Apply the nonlinear bound to each paired trajectory before aggregation. A large final mean alone cannot establish cross-axis transport, isolate an attention head or imply improved prediction on new data.

## What happened in the model?

[Explore blocks 24 to 32](https://www.raulv.dev/KAM/receiver-rewrite.html) · [Parent direction experiment](BALANCED_CHANNEL.md#where-in-the-model-does-the-preference-change) · [Aggregate measurements and intervals](RESIDUAL_TRANSPORT_RESULTS.json) · [Intervention code](receiver_checks/interventions.py)

**Two ways to ask whether a number is present.** Read the answer logits directly from an intermediate layer, or change just one component there and let the model finish. On these number swaps the answers to those questions differ substantially.

We reused the opened SportSett 2017 comparison, with 24 held games in 20 connected components. The unit direction depends on both candidate numbers. The initial edit uses a second input in which the numbers have been swapped. At the last position before the answer, subtract the projection of that swap edit onto the answer direction at block 24 and add only the remainder to the original state. Earlier positions retain the original context. Call this the complement run. All 288 combinations of game, endpoint, attention mode and order exactly replayed the original native and swapped margins, full block-24 patch and complement effects.

At a later block take the difference between the complement run and native at the same position. On separate forward passes, retain just its answer projection, remove that projection, or retain a signed coordinate permutation of the projection at the same pre-cast norm. Restoring the native state gave the native margin, and reinstating the whole change gave the complement margin. Each result below is the mean of native minus edited current-versus-previous log odds in nats. Removal is the drop in the complement effect when we remove the projection.

| Block 28 | Original complement | Keep only projection | Loss on removal | Keep minus permutation, paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Protected, current first | 4.082 | 1.537 | 1.561 | 1.534 [1.343, 1.759] |
| Protected, previous first | 4.003 | 1.517 | 1.557 | 1.522 [1.256, 1.807] |
| Flash, current first | 4.117 | 1.552 | 1.609 | 1.561 [1.375, 1.755] |
| Flash, previous first | 4.095 | 1.557 | 1.632 | 1.572 [1.307, 1.858] |

**The primary test failed in all four settings.** At the prespecified block 28, projection alone carried 37.7–38.0% of the original complement effect. Removal cost 38.2–39.8%. Both had to reach 50% in each setting. The projection beat the permutation by more than 0.25 nats with positive paired lower endpoints and positive seed means in all four. Ratios compare pooled means. Intervals use 5,000 paired bootstrap draws of the 20 all-source components, with game weighting, the same three endpoints and both layouts together.

**Worked example.** With protected attention and the current column first, applying the output weights early gives a 6.403-nat difference at block 28. Keeping just the projection there changes the final answer margin by 1.537 nats. Dividing by 4.082 gives 37.7%. A model can make a fact readable in a layer and still depend on other directions when it produces the actual prediction.

The other depths were descriptive. Keeping the projection recovered 24.4–25.3% at block 26 and 61.4–63.8% at block 30. The block-30 direct readout reached 9.28–10.23 nats. The corresponding unnormalized signed displacements continued to grow on average through the last two blocks, even as the normalized readout shrank. The native scale changes across layers.

At block 32 the numerator contributed 4.15–4.23 nats, the scale term subtracted 0.10–0.14 and the signed numerical discrepancy averaged between −0.009 and +0.013 nats across settings. The largest absolute single discrepancy was 0.217. These are separate from the initial casting effect. At block 24 the absolute value of each setting's mean signed displacement was under 0.00005, which does not bound individual leakage. The data show increasing projection and a later downstream effect. They cannot establish the amplification bound above or a universal circuit. Neither attention mode wins a general prediction comparison here.
