# A visible pattern can identify the wrong axes

**Keep the supervised fit when the input pattern is weak or absent.** With 8,192 examples, projecting onto the positive-prior line cost 123.57 millinats at ρ = .05 but saved 45.47 at .20. The corresponding paired intervals were [99.97, 147.17] for harm and [37.49, 53.45] for gain. A strong pattern of the opposite sign made the estimate precise around the wrong line. Labels could choose the sign in strong signals. They did not make a random line useful.

![Paired gains over training and final errors by law](phase.png)

## What inputs can reveal

Draw a point of radius √2 with latent angle φ of density (1 − ρ cos 4φ)/(2π). Observe u+iv = √2 exp(i(φ−θ)) with one uniform hidden rotation θ per stream. Every law has mean zero and identity covariance because its first and second angular harmonics vanish. The observed density at angle α depends only on ρ cos(4α+4θ). Thus (ρ, θ) and (−ρ, θ+π/4) give **exactly the same unlabeled sample law for every sample size**. Their product coefficient lines are perpendicular in the basis (uv, (u²−v²)/2). For any estimated unit line with components (a,b) in one true frame, the squared leakages in the two worlds are b² and a². Their sum is one, so at least one expected risk is ≥ 1/2, including randomized rules. A sign assumption or other information is indispensable.

At zero the observations are independent of θ. Conditional on any unlabeled estimate, absolute error modulo 90° is uniform on [0°,45°] under the uniform prior. Its mean is 22.5° and mean squared leakage is 1/2. The observed positive-prior mean was 21.78° [20.97,22.59] and leakage .481 [.459,.503] (pointwise). The sham averaged 22.61°. Fixed minus sham loss was −30.41 [−101.85,41.02] millinats. This imprecise contrast cannot establish equivalence. The impossibility is about unlabeled orientation, with no lower bound claimed for arbitrary supervised loss.

For known nonzero sign, Z = −sign(ρ)(u−iv)⁴/4 has unit modulus. Integrating the fourth harmonic gives E Z = m exp(4iθ) with m = |ρ|/2. Hence the line is identifiable modulo the sign of its fitted scalar. The estimate takes half the argument of the sample mean as coefficient angle. Changing prior sign rotates this angle by 90° with exactly the same sample noise.

## Finite sample guarantee

Write the sample mean in the true frame as d exp(4iδ), d ≥ 0, where δ is physical error modulo 90°. Set a = cos 2δ, b = sin 2δ. Its squared deviation from m is

    E = (d − m(a²−b²))² + 4m²a²b².

If E < m², the estimated harmonic lies in the correct half-plane, so a² > b² and 2m²b² ≤ E. For independent draws the expected E is (1−m²)/N. Markov therefore gives, for 0 < t ≤ 1/2,

    Pr(sin²(2δ) ≥ t) ≤ min(1, (1−m²)/(2Nm²t)).

At N = 8192 and |ρ| = .9 the bound at t = .01 is .0241 rounded up. At .05 it is vacuous. This is a sufficient perturbation bound, not a prediction of the SGD crossover. For the label correction, express the true unit coefficient as (a,b) in the estimated basis, choosing the transverse sign accordingly. If a² > b² and the supervised pair (u′,v′) has squared error below both (a±b)²/2, then |u′| > |v′|. Those are squared distances to the two decision boundaries. The guarantee needs no independence between fits.

[Lean](Axes.lean) checked the two-world algebra, decomposition, half-plane implication, local bound and sign-choice implication. [Axiom audit](Axes.audit) lists only propext, Classical.choice and Quot.sound. Integration, independence, probability bounds and empirical results are outside Lean.

## How the intervention worked

In each stream, the label is Bernoulli with logit xy + 0.6h, h an independent fair sign. We trained one logistic model on the intercept, history and both quadratic features with SGD (step .4, batches of 32, zero start). At each checkpoint we kept intercept and history and projected the fitted coefficient pair onto each candidate line. The sham rotates the estimated line by a uniform independent offset. The sign correction picks the larger absolute projected coefficient, using labels through the supervised fit. All moment estimates use just the prefix. Test inputs use either the native law or (4x,y/4) before observation. The latter preserves xy but magnifies errors on the squared terms. Scores integrate expected binary log loss above Bayes over both history signs and 256 angles. Each row below uses the same 1,024 streams within and across arms and laws.

| ρ | Supervised | Positive prior | Negative prior | Sham | True | Label choice |
|---:|---:|---:|---:|---:|---:|---:|
| -0.9 | 74.57 | 107.15 | 2.48 | 887.48 | 1.63 | 2.48 |
| -0.5 | 66.42 | 112.56 | 4.43 | 860.19 | 1.70 | 4.43 |
| -0.2 | 60.70 | 128.63 | 17.49 | 845.69 | 1.69 | 17.49 |
| -0.05 | 63.47 | 306.78 | 204.04 | 831.65 | 1.68 | 204.04 |
| 0.0 | 66.50 | 805.59 | 811.83 | 836.00 | 1.67 | 792.18 |
| 0.05 | 64.75 | 188.32 | 292.56 | 836.42 | 1.69 | 188.76 |
| 0.2 | 61.17 | 15.70 | 135.35 | 823.50 | 1.69 | 15.70 |
| 0.5 | 56.09 | 3.79 | 129.35 | 807.94 | 1.73 | 3.79 |
| 0.9 | 48.80 | 2.30 | 131.62 | 775.29 | 1.74 | 2.30 |

Entries are final excess millinats per prediction under stretch. At −.9 the positive estimate missed by 44.80° on average. Reversing the wrong sign on the very same sample saved 104.66 [95.41,113.91] millinats there and 129.32 [122.52,136.13] at +.9. Correctly signed projection still trailed the true line by .86 and .56 respectively. Sham penalties relative to informed were 885.00 [832.44,937.56] and 772.99 [725.11,820.87]. A perpendicular projection can discard nearly the entire product coefficient, whereas a random projection can retain substantial amplitude in a damaging direction. Angle alone does not rank all losses.

Label choice matched the informed line on all 1,024 final streams at each endpoint. The registered 5-millinat rule passes mechanically. Its paired standard errors are zero, so this is an observed match only. With no observed errors the one-sided 95% binomial upper limit per endpoint is 1−.05^(1/1024) ≈ .29% for disagreement, which does not itself bound rare-event loss. At zero, label choice reduced mean angle error to 11.09° but still cost 725.68 millinats over supervised.

**Falsifiable boundary.** With this same schedule and test stretch, a fresh paired replication should show harm at +.05 and gain at +.20 after 8,192 labels. At +.20 the mean gain changed from negative after 1,024 labels to positive after 4,096. This is a discrete, optimizer-dependent observation. There is no fitted universal cutoff. Varying ρ also changes product variance and label information. Causal sign comparisons are within each law. These statements concern synthetic circles, one optimizer and a known target family. They do not establish benefits on language data.

## Reproduction and checks

[All checkpoints](metrics.csv) use pointwise ±1.96 SE. [Sixteen final contrasts](primary.csv) use first minus second and ±3.1 paired SE for an approximate 95% family target. The nine supervised minus positive contrasts, two endpoint triples (corrected, wrong and sham minus informed) and zero positive minus sham were specified before running. The independent unit is a stream, not a minibatch. Figure cells use pointwise intervals.

Run plot.py with NumPy and Matplotlib for the aggregate figure. In a fresh copy, run study.py without arguments for a CPU fixture. Then run python study.py J on CUDA for each J from 0 through 3. Run python analyze.py . followed by python verify.py . and python plot.py. The original GPU runs used PyTorch 2.8.0+cu128 and NumPy 2.3.2. From a Lean 4.23.0 environment with matching Mathlib run lean -DwarningAsError=true Axes.lean.

[Independent NumPy checks](verification.txt) replayed training for every sixteenth stream in all laws at all four checkpoints, rescored all 221,184 arm/checkpoint rows in observed coordinates, doubled quadrature on the same subset, and recomputed the primary intervals. Maximum absolute loss differences were below 4 × 10⁻¹² millinats for both scoring checks. The audit checks numerical reproducibility, not generalization.
