# Learning the right product can still give the wrong prediction

A quadratic query learned almost exactly the coefficient we wanted. Multiplying one input by four and dividing the other by four left that coefficient unchanged. Yet the prediction error increased by **43 times with SGD and 29 times with Adam**. The cause was visible in the rest of the learned function.

![Four maps of excess loss. Balancing the two input magnitudes protects against reciprocal scaling. A learned quadratic helps when both magnitudes grow. Combining both changes handles both shifts.](balance.png)

The maps average the loss at each pair of magnitudes over all signs, training streams and both optimizers. The boxes mark the three evaluation regions. The area between boxes illustrates the fitted functions. It does not enter the registered decisions.

## What the query must learn

Let $x,y,h$ have independent fair signs, with $|h|=1$. A binary label has true log odds $xy+0.6h$. We train on independent magnitudes uniform on $[0.5,1.5]$. The larger panel changes both ranges to $[1.6,2.4]$. The rescaled panel instead uses $(4x,y/4,h)$ on the original draws. Only the second change preserves each target probability.

The two fixed keys $\pm1/2$ turn the scalar query into predicted log odds. Each main model has an affine skip and eight learned units, 36 coefficients in total. We vary two choices.

* **Feature map.** Use SiLU or a signed sum of learned squared projections $\sum_j c_j(u_j^\top r)^2/4$. The latter takes raw coordinates $r=(x,y,h)$ and can learn a product because $[(x+y)^2-(x-y)^2]/4=xy$. The factor $1/4$ matches the quadratic term of SiLU near zero.
* **Input geometry.** Leave the inputs alone or replace them by $B(r)=(\operatorname{sgn}(x)\sqrt{|xy|},\operatorname{sgn}(y)\sqrt{|xy|},h)$. This balances the magnitudes while keeping the product and signs. We supplied this symmetry using knowledge of the task.

## Two shifts, two distinct effects

On the binding law, all four heads recovered the interaction in their training range. Balancing SiLU corrected reciprocal rescaling but failed on larger magnitudes. The raw quadratic passed the larger panel but failed after rescaling. Only the balanced quadratic passed both corrections.

| Gain of balanced quadratic over raw SiLU, millinats per example | SGD | Adam |
|---|---:|---:|
| Training range | 2.77 [2.17, 3.37] | 2.51 [1.40, 3.62] |
| Larger | 31.19 [27.90, 34.49] | 40.08 [36.47, 43.69] |
| Rescaled | 236.11 [190.77, 281.45] | 150.56 [126.45, 174.67] |

Balanced quadratic recovery was 507/512 with SGD and 471/512 with Adam on every panel. Its logits were bitwise identical on the paired original and rescaled inputs. Even balancing only at inference gave the raw-trained quadratic 5.33 and 8.04 millinats of rescaled excess loss. These are descriptive checks. The three-parameter linear readout given $(1,xy,h)$ had the lowest loss throughout. With exact prior knowledge, this simpler solution suffices.

## How the interaction score missed the problem

For each fixed $h$, write the raw quadratic as

$$
q=a+b x+c y+d x^2+e y^2+f xy .
$$

Averaging over independent signs cancels every term except $fxy$ in the interaction ratio $E[xy\,q]/E[(xy)^2]$. That ratio therefore equals $f$ on all three panels. But the full logit changes by

$$
q(4x,y/4)-q(x,y)=3b x-\tfrac34c y+15 d x^2-\tfrac{15}{16} e y^2 .
$$

The $xy$ term cancels. Small errors elsewhere can dominate. The two squared terms together accounted for **97.3% and 94.9%** of mean squared logit change, respectively. These percentages concern logit drift, a different quantity from log loss.

In a [post hoc intervention](REMOVAL.json), we removed $d(x^2-13/12)+e(y^2-13/12)$ from the trained logits. Centering preserves their mean on the training law. A same-count control instead removed the two fitted $xh,yh$ terms. Neither experiment refitted the model.

| Rescaled excess loss | SGD | Adam |
|---|---:|---:|
| Raw quadratic | 243.11 | 255.71 |
| Remove two centered squares | 18.13 | 28.92 |
| Remove two interactions with history | 239.50 | 247.51 |

The control matches the number of coefficients. Their magnitudes and the resulting changes in log odds can differ.

## When balancing throws away the answer

For any $t>0$, $B(tx,y/t,h)=B(x,y,h)$. Off the axes, two inputs have the same representative precisely when one is a positive reciprocal rescaling of the other. If either magnitude is zero, the convention maps both first coordinates to zero. This merges separate axis cases.

On the affine control the correct logit is $x+0.6h$. It changes by $(t-1)x$ under rescaling. A balanced model must give one logit to both examples, so their average squared logit error is at least $((t-1)x)^2/4$. On this control, balanced quadratic rescaled excess log loss reached 242.21 and 243.27 millinats. Raw quadratic loss was 1.61 and 1.80. The symmetry is useful only when the target respects it.

[Lean 4 proof](OrbitBalance.lean) · [Axiom audit](OrbitBalance.audit). Eleven statements check the orbit geometry, squared-error lower bound and quadratic contrast identities. The measurements are separate.

## Evidence and checks

We used 512 independent streams per law paired across heads and optimizers. Each stream contained 512 updates of 32 labels with SGD at 0.4 or Adam at 0.04. Excess loss is relative to the known conditional law. The [aggregate results](BALANCE.json) include both laws, all five checkpoints, controls and decisions. Hit counts require the interaction ratio in $[0.75,1.25]$. For both optimizers, recovery required at least 410 hits and adjusted lower limits above 20 millinats of gain over both simple dot and a matched affine head. Transfer required native recovery. A correction additionally required a lower limit above one millinat versus raw SiLU on the shift and above −5 on native inputs.

The paired intervals use 3.7 standard errors, conservative for a two-sided Bonferroni 95% family target across 126 final comparisons with 511 degrees of freedom. We integrated all signs with 12-point Gauss–Legendre quadrature per magnitude. Independent NumPy replay of 11,520 metric vectors matched losses within $10^{-12}$ millinats. Doubling the quadrature order on the final replay subset changed loss by at most $1.32\times10^{-7}$ millinats. Hard calibration bins were less stable, differing by up to 0.50 percentage points. This study concerns two known synthetic laws. It cannot establish an advantage specific to retrieval or generalization to text.

[Reproduction instructions](REPRODUCE.md) · [Training source](study.py) · [Reducer](reduce_balance.py) · [Independent checks](verify_balance.py) · [Intervention source](replay_balance.py) · [Figure source](plot_balance.py)
