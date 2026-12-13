# How two updates can look closer while staying just as far apart

Start with candidate updates $(1,0,0)$ and $(0,1,0)$. Their cosine is zero. Add the same history $(0,0,3)$ to both. Their cosine rises to 0.9. Their difference is still $(1,-1,0)$, with length $\sqrt{2}$. Even their symmetric relative distance drops from $\sqrt{2}$ to $\sqrt{0.2}$ because the updates themselves grew.

The theorem `orthogonal_history` proves the general case. For orthogonal candidates of equal squared length $s>0$, adding a common perpendicular vector of squared length $u>0$ raises cosine from zero to $u/(s+u)$ and reduces relative distance while preserving the difference vector. The example illustrates the geometry of a shared translation. It does not assert that a particular optimizer state arose in training.

## Which part of AdamW cancels?

Consider one coordinate of the positive quantity subtracted from a weight. Let $x,y$ be two clipped gradients with the same previous first moment $m$. Write $\beta$ for its history weight, $\alpha$ for the learning rate divided by the first-moment bias correction, and $d_g$ for the positive bias-corrected second-moment denominator including epsilon. Let $w$ denote the common decay contribution.

$$V_g=\alpha(1-\beta)g/d_g,\quad M_g=V_g+\alpha\beta m/d_g,\quad W_g=M_g+w.$$

With $\Delta A=A_x-A_y$, the `residual`, `decay_cancel` and `shared` theorems give

$$\Delta W=\Delta M=\Delta V+z,\qquad z=\alpha\beta m(1/d_x-1/d_y).$$

Decay cancels exactly. Common history cancels if the denominators match. Using the same previous second moment still permits different denominators because the current squared gradients can differ. The shared-denominator control in this study uses the observed denominator and omits the history term. Adding that term with this same denominator would leave the control's absolute difference unchanged.

Across coordinates, `history_energy` gives the change in squared separation,

$$\|\Delta M\|^2-\|\Delta V\|^2=2\langle\Delta V,z\rangle+\|z\|^2.$$

History shrinks absolute separation only when the cross term is negative enough to overcome the final term. This calculation is local to fixed incoming state and clipping. It does not compare later trajectories.

## Reading the three measurements

For nonzero update vectors $X,Y$, set $r=\|X\|/\|Y\|$ and $c=\cos(X,Y)$. The `relative` theorem derives

$$\frac{2\|X-Y\|^2}{\|X\|^2+\|Y\|^2}
=\frac{2[(r-1)^2+2r(1-c)]}{1+r^2}.$$

The left side is the square of the reported symmetric relative distance. The two terms on the right separate length imbalance from angular disagreement. Absolute RMS separation keeps the original update scale. For the pooled statistics, concatenate the coordinates over all measured steps within one start before forming ratios. The identity need not hold after separately averaging the ratios across starts.

[Lean proof](AdamShift.lean) · [Axiom audit](audit.log)

The seven results use exact real arithmetic. They do not certify floating-point subtraction or the optimizer implementation. In a matching Lean and Mathlib 4.23.0 project run `lake env lean -DwarningAsError=true AdamShift.lean` with the source in the project root. The audit lists only propext, Classical.choice and Quot.sound.
