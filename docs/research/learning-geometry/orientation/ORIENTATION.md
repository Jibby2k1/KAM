# Can a model recover the right axes from its inputs?

The model sees a cloud of points. Its job is to predict a binary outcome from the product of two hidden coordinates and a history sign. Each training stream hides the coordinates behind a different random rotation. At test time one hidden coordinate grows by four and the other shrinks by four. Their product stays fixed.

**A small directional error mattered more than the length of the learned coefficient vector.** In the compact model, estimating the axes from training inputs alone reduced rescaled excess loss from 52.82 to 1.99 millinats with SGD and from 112.37 to 2.37 with Adam. Those scores came within 0.12 millinats of a model given the true axes. Normalizing the same learned coefficients to the correct length left losses at 52.35 and 109.28.

![The first stream's observed inputs and recovered axes, loss as a function of angular error, and training results for five compact readouts.](orientation.png)

## What changed the prediction?

The trace-free model can represent the product at any rotation. It passed the native test, beating the fixed-axis and same-size controls by more than 32 millinats on average with both optimizers. It failed the robustness test. Median orientation errors of about one to two degrees were enough to let large squared terms into predictions after rescaling. A deterministic projection of the already fitted compact model onto the estimated line nearly matched refitting on that line. Projection changes the coefficient length as well as its direction. The unit-length intervention separately tested whether correcting length alone sufficed.

All entries are excess binary log loss over Bayes in millinats per example at update 512, averaged over 512 paired streams. Each cell shows SGD / Adam. The first three columns use the hidden product target and the final column uses a squared radius target. Lower is better.

| Readout | Native | Larger | 4× stretch | Radius, native |
|---|---:|---:|---:|---:|
| Affine dot | 114.79 / 115.03 | 612.77 / 613.16 | 126.51 / 128.29 | 21.75 / 22.01 |
| Full quadratic | 4.75 / 6.16 | 3.28 / 5.63 | 105.57 / 236.02 | 5.58 / 6.74 |
| Fixed observed product | 37.55 / 38.43 | 113.31 / 113.94 | 2427.54 / 2441.84 | 23.84 / 24.50 |
| Trace-free pair | 4.66 / 5.85 | 2.68 / 3.51 | 72.94 / 134.54 | 24.32 / 25.17 |
| Observed product and radius | 37.66 / 38.75 | 115.76 / 120.97 | 2432.49 / 2464.23 | 5.12 / 6.09 |
| Estimated axes | 4.55 / 5.46 | 2.64 / 3.15 | 22.97 / 27.60 | 24.19 / 24.77 |
| Perpendicular coefficient line | 116.68 / 117.20 | 619.72 / 620.94 | 199.06 / 286.28 | 23.47 / 24.11 |
| True axes | 4.55 / 5.46 | 2.64 / 3.15 | 22.85 / 27.49 | 24.19 / 24.77 |
| Compact pair | 1.98 / 2.64 | 1.35 / 1.94 | 52.82 / 112.37 | 21.03 / 21.61 |
| Compact, normalized | 1.32 / 1.71 | 0.20 / 0.30 | 52.35 / 109.28 | 93.96 / 88.30 |
| Compact, projected | 1.88 / 2.41 | 1.32 / 1.87 | 1.99 / 2.52 | 20.91 / 21.39 |
| Compact, estimated axes | 1.87 / 2.26 | 1.32 / 1.58 | 1.99 / 2.37 | 20.91 / 21.22 |
| Compact, true axes | 1.87 / 2.26 | 1.32 / 1.58 | 1.87 / 2.26 | 20.91 / 21.22 |

The larger readout includes extra linear terms and interactions with history. With those terms held constant across arms, estimating the axes improved on the trace-free pair by **49.98 [38.59, 61.36]** and **106.94 [83.13, 130.75]** millinats on the stretched distribution. For the compact readout the gains were **50.83 [39.29, 62.38]** and **109.99 [85.44, 134.55]**. The compact readout is a stronger prior about which variables matter. Its lower loss even with known axes suggests the extra terms can also hurt transfer.

The negative control matters. When the target genuinely needs the squared radius, removing it costs 18.74 and 18.43 millinats against the full quadratic on native inputs. The benefit depends on the target and on a visible pattern in the input distribution. No text or full language model was tested.

## Why a one-degree error matters

Write the observed coordinates as $u=x\cos\theta+y\sin\theta$ and $v=y\cos\theta-x\sin\theta$. Two trace-free quadratic features suffice to recover the product at any angle.

$$
A=uv,\qquad B=(u^2-v^2)/2,\qquad xy=A\cos(2\theta)+B\sin(2\theta).
$$

The pair rotates at twice the input angle. Its span is unchanged by a rotation. This statement concerns representability. A coordinate-wise optimizer such as Adam can follow different trajectories in different frames.

Suppose a fitted pair corresponds in the true coordinates to $a xy+b(x^2-y^2)/2$. Assume the other terms are correct. After reciprocal scaling by $k$, averaging squared **logit** error over the sign of $y$ gives

$$
(a-1)^2 (xy)^2 + \frac{b^2}{4}(k^2 x^2-y^2/k^2)^2.
$$

Normalization rescales any nonzero leakage $b$. It cannot set it to zero. Even at unit length, an angle error $\delta$ gives $b=\sin(2\delta)$. For $k=4$ the second term is at least $(247/128)^2 b^2$ over the entire original magnitude range. Separately, [numerical integration of log loss](angle_cost.py) gives 0.0196 millinats of excess loss at 1° on native inputs and 9.907 on the stretched distribution. The calculation isolates orientation by holding the history term and amplitude exact.

## What information reveals the axes?

The observations have equal variance on both axes and zero covariance. Second moments cannot identify the orientation here. The shape of the cloud does reveal it. The fourth complex moment tracks four times the angle. With $m=E[x^2]=13/12$ and $E[x^4]=121/80$, sign symmetry and independence imply

$$
-E[(u-iv)^4]= e^{4i\theta}\left(6m^2-2E[x^4]\right)
=\frac{241}{60} e^{4i\theta}.
$$

The estimated product line uses half the argument of the negative sample fourth moment as its coefficient angle. The line is identified up to sign, which a single fitted coefficient resolves. A perpendicular coefficient line supplies the wrong-direction control. For the compact model the median axis error modulo 90° fell from 1.40° / 2.07° to 0.058° / 0.058°. The estimator uses an extra unlabeled pass over all 16,384 training inputs per stream, including at early checkpoints. The prior assumes the fourth moment has the specified sign in the hidden coordinates. Rotationally symmetric inputs would remove the signal.

### A finite-sample bound on orientation error

In true coordinates, let the population fourth moment after negation be $\mu=241/60$. Let its sample estimate be $d e^{4 i\delta}$, with $d\ge0$. Put $a=\cos(2\delta)$ and $b=\sin(2\delta)$. The complex squared error controls the leakage directly.

$$
|d e^{4i\delta}-\mu|^2
=(d-\mu)^2+4d\mu b^2
\ge \mu^2 b^2.
$$

Subtracting the lower bound leaves $(d-\mu)^2a^2+(d^2+2d\mu)b^2$. Independent averaging gives $E[b^2]\le\operatorname{Var}(-(u-iv)^4)/(N\mu^2)$, using mean squared complex deviation for variance. [Exact rational arithmetic](bound.py) gives variance $171859/6300$, hence $E[b^2]\le0.00010321$ for $N=16384$.

For an idealized unit-length predictor with the correct sign and exact history, $a\ge0$ implies $(a-1)^2\le b^2$. The previous logit identity then bounds the mean squared error on fresh independent inputs. The curvature of binary log loss is at most $1/4$ and its expected derivative vanishes at the correct logit. Taylor's theorem puts the expected excess loss at most one eighth of that mean squared error, or **1.257 millinats** after 4× stretching. This bound covers orientation estimation under those assumptions. It excludes fitted sign, amplitude, history and additional nuisance terms. It was derived separately from the empirical decision rules.

[Lean source](Orientation.lean) · [Compiler and axiom audit](Orientation.audit). Lean 4.23.0 and Mathlib v4.23.0 verified 15 statements with warnings treated as errors and only standard axioms. The proof covers the quadratic and fourth-harmonic rotation identities, finite sign cancellation, deterministic leakage and rescaling inequalities, and a finite radial obstruction. Independence, moment integration, the Taylor argument and training outcomes are outside the Lean certificate.

## Design and decisions

Each law has 512 independent streams with uniform hidden angle on $[0,2\pi)$ held fixed within each stream. All models and both optimizers share the streams. Independent signs are fair, $h=\pm1$, and the magnitudes of $x,y$ are independent uniforms on $[0.5,1.5]$. Larger inputs use $[1.6,2.4]$. The true logits are $xy+0.6h$ for binding and $(x^2+y^2)/2-m+0.6h$ for the radial control. Every readout starts at zero and trains on 512 batches of 32 sampled labels with SGD at 0.4 or Adam at 0.04. The evaluation uses true conditional probabilities, all sign combinations and order-12 Gauss–Legendre quadrature in each magnitude. Only known-axis controls see the latent orientation during fitting.

The larger polynomial basis starts from $(1,u,v,h,uh,vh)$. The trace-free fit adds $A,B$. The matched control replaces $B$ by the centered squared radius and the full fit keeps all three. The compact fit starts from $(1,h)$. Estimated and true axes reduce the pair to one feature. The normalized versions set the pair length to one and the projected version projects both fitted coefficients onto the line inferred from training inputs. These frozen edits leave all other coefficients unchanged.

The 54 prespecified contrasts use paired intervals of 3.5 standard errors across training streams, conservative for a 95% Bonferroni family target. Native recovery, the training-moment correction, both compact direction corrections, proximity to the known orientation and radial harm passed their criteria. Robustness of the unrestricted trace-free pair and repair by normalization failed. [Decision rules](DECISIONS.md) and [all aggregate measurements](ORIENTATION.json) include the controls and checkpoints.

An independent replay checked 91,392 metric rows including every final score. The largest loss discrepancy was below $8\times10^{-12}$ millinats and every interval agreed within $5\times10^{-13}$. Doubling quadrature order for every 64th final stream changed loss by at most $5.82\times10^{-6}$ millinats. The ten-bin calibration statistic moved up to 0.0064 in probability units. It did not enter the decision rules.

[Reproduction](REPRODUCE.md) · [Training source](study.py) · [Independent verification](verify_orientation.py) · [Figure source](plot_orientation.py)
