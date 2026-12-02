# E516 · Local K/V interaction and downstream readout

Let \(x_{00},x_{10},x_{01},x_{11}\) be the complete states of four counterfactuals at one cut in a frozen model. The axes change keys and values. Write \(x=x_{00}\), \(a=x_{10}-x\), \(b=x_{01}-x\) and \(c=x_{11}-x_{10}-x_{01}+x\). Continue each state with the same scalar map \(F\). The output can be a score, a margin or a loss. Define the additive shadow \(z=x+a+b\). The output interaction is exactly

\[
\begin{aligned}
I_F
&=F(x_{11})-F(x_{10})-F(x_{01})+F(x_{00}) \\
&=\underbrace{F(z+c)-F(z)}_{\text{transport of the local mixed state}}+
  \underbrace{F(z)-F(x+a)-F(x+b)+F(x)}_{\text{downstream rectangle}}.
\end{aligned}
\]

When the cut is the immediate fixed-query attention read and the remaining compulsory downstream state agrees, the local mixed state is the weighted value-edit term from [the fixed-state attention proof](../attention_kv_interaction_lean/README.md). A linear output projection maps that term linearly. At a cut after multiple edited layers, \(c\) includes the cross-effects accrued before the cut. A coordinate-only intervention can omit states that vary across the four arms. Lean checks the exact signed correction from such a reference experiment to the original four cells, and bounds its magnitude by the sum of the individual output errors.

## Sign certificate

A finite Lipschitz bound \(L\) between \(z\) and \(z+c\) puts \(I_F\) within \(L\|c\|\) of the measured rectangle. Both endpoints can occur. A directional certificate uses a continuous linear map \(D\). Suppose \(F\) is differentiable on the relevant segments, \(\|DF(p+b)-DF(p)\|\le M\|b\|\) on \(p\in[x,x+a]\), and \(\|DF(p)-D\|\le B\) on \(p\in[z,z+c]\). Then

\[
|I_F-Dc|\le M\|a\|\|b\|+B\|c\|.
\]

The first bound applies the mean-value inequality to \(p\mapsto F(p+b)-F(p)\). The second applies it to \(p\mapsto F(p)-Dp\). A \(Dc\) margin strictly greater than the budget certifies a positive interaction. A margin strictly below the negative budget certifies a negative interaction. Equality allows a tie. These comparisons use the chosen activation-space norm and its corresponding operator norm.

If the derivative along the transport segment changes by at most \(M\|p-z\|\) from \(DF(z)\), use \(D=DF(z)\). Along \(z+tc\) the scalar remainder has derivative bounded by \(Mt\|c\|^2\). Comparing it to both signs of a quadratic gives the sharper checked result

\[
|I_F-DF(z)c|\le M\|a\|\|b\|+\tfrac12 M\|c\|^2.
\]

Both terms are attained together for \(F(t)=t^2/2\), \(x=0\), and \(a=b=c=1\), with \(M=1\).

## Exact sign reversal with normalized attention weights

Take weights \((1/3,2/3)\to(2/3,1/3)\) and values \((2,-1)\to(5,-1)\). A two-key softmax produces those weights by swapping logits \(0\) and \(\log 2\). The four local reads are \(0,1,1,3\), with \(c=+1\). For \(F_\kappa(t)=t-\kappa t^2\), the rectangle is \(-2\kappa\), transport is \(1-5\kappa\), and \(I_F=1-7\kappa\). Each of these readouts is strictly increasing on \([0,3]\).

| Curvature coefficient \(\kappa\) | Transport | Rectangle | Final interaction |
|---:|---:|---:|---:|
| 0 | 1 | 0 | 1 |
| 1/7 | 2/7 | −2/7 | 0 |
| 1/6 | 1/6 | −1/3 | −1/6 |

The sign changes at exactly \(\kappa=1/7\). With \(c=0\), the same nonlinear readout can still produce a nonzero final interaction.

## Experimental interpretation

A same-checkpoint five-state readout can measure both terms by retaining the four original forward paths and adding one continuation from \(x_{10}+x_{01}-x_{00}\). At the selected cut fix every downstream input and external condition, or inject a full state that includes the other needed inputs. Replay all four captured states through the identical suffix and verify that they recover the original outputs before interpreting the additive shadow. Lower-precision arithmetic, masks, caches and hardware execution remain empirical controls. The additive shadow is synthetic and can fall outside the distribution of naturally occurring states. The decomposition depends on the cut and chosen output scale. Its conclusions concern the specified readout and counterfactuals.

For a sham-relative output contrast, apply the decomposition separately to the authentic and sham four-cell tables, then subtract. This attributes the difference at the chosen cut. The E508 fixed-query equation additionally requires a common incoming state and consistent K/V inputs across the corresponding factorial cells. A sham that draws a separate delta from each earlier edited path can violate that premise.

Generated checks cover 4,096 exact rational rosters. Replay with Lean 4.23.0, built Mathlib 4.23.0 at the pinned commit listed in check.sh, and Python 3.10 or later.

~~~sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
~~~
