# An optimizer gain shared by dot attention and learned splines

**The relative query and key update lowered average log loss in all 24 paired comparisons.** Those comparisons share training runs. There are three starts, two architectures and four previously examined samples. The experiment did not establish that the update benefits splines more, and it missed the prespecified requirement for broad transfer.

![Training trajectories and evaluation intervals](held.png)

## What changed?

A decoder turns each token position into a query and a key. AdamW normally adjusts each parameter using running estimates of its gradient and squared gradient. Here we kept AdamW everywhere except the query and key data updates. For each of these projections we used the current gradient direction and set the length of the step proportional to the current weight norm. We included each bias with its weight matrix.

    step = − learning_rate × fixed_factor × ‖weights‖ × gradient / ‖gradient‖

Skip the data change for a zero gradient. At initialization the fixed factor matches the length of the first AdamW data step in that block. The standard and relative models start with identical predictions. Both retain decoupled weight decay. This changes the use of momentum, coordinatewise adaptation and step size together. We cannot attribute any gain solely to scale symmetry.

The dot model uses ordinary scaled dot products. The spline model groups adjacent query coordinates in pairs. In each plane, two initially perpendicular projections feed absolute values. Each feature has a trainable input angle and signed amplitude along a fixed output direction. This adds 384 trainable scalars over two blocks. Amplitudes start at zero.

## Results

PPL is the arithmetic mean of the three per-start perplexities. Savings are mean AdamW minus relative negative log likelihood in millinats per target. A positive saving favors the relative step.

| Sample | Architecture | Targets per start | AdamW PPL | Relative PPL | Saving and adjusted interval |
|---|---|---:|---:|---:|---:|
| Europe PMC | Dot | 38,400 | 256.28 | 255.23 | +4.13 [1.07, 8.49] |
| Europe PMC | Spline | 38,400 | 256.28 | 255.19 | +4.28 [0.97, 8.84] |
| Kubernetes | Dot | 15,000 | 404.18 | 401.91 | +5.61 [−5.26, 14.19] |
| Kubernetes | Spline | 15,000 | 404.56 | 401.94 | +6.49 [−3.89, 14.59] |
| Reuters | Dot | 76,800 | 38.84 | 38.49 | +8.97 [3.40, 13.49] |
| Reuters | Spline | 76,800 | 38.80 | 38.47 | +8.35 [2.95, 12.59] |
| BillSum | Dot | 76,800 | 17.25 | 17.05 | +11.85 [5.10, 17.62] |
| BillSum | Spline | 76,800 | 17.25 | 17.03 | +12.45 [5.67, 18.29] |

The prespecified rule required both architectures on both shifted samples to save at least 5 millinats, have positive lower bounds and improve in all three starts. The Europe PMC means were too small. The Kubernetes intervals crossed zero. On that sample the average Brier score also worsened slightly for both models. Mean calibration error rose on both shifted samples and fell on both familiar ones.

A secondary paired comparison asks whether the optimizer gain was larger for the spline. The intervals for this difference included zero on all four samples. This is a limited result for a small decoder. It does not establish equivalence, an architecture win or a general replacement for AdamW.

## How can identical predictions lead to different learning?

Multiply queries by four and divide keys by four. All dot products are unchanged. The absolute-value correction also scales with its input. In the stress test we explicitly compensated for the known scale when measuring the global gradient clipping norm and matching the initial relative rate. Ordinary AdamW used its usual clipping. This is a combined test of the update and its clipping convention.

At start 71000 all 512 training losses matched exactly between relative copies at scale one and four. After reversing the scale, the saved model tensors were identical at steps 128, 256, 384 and 512. At step 512, the corresponding AdamW copies differed by 0.0412 nats of mean KL for dot and 0.0410 for spline on eight training windows. The main quality comparison above used only scale one. An invariant training trajectory could still be a poor one.

![Balanced coordinates and a rotation test](motion.png)

A separate 16-step float64 dot experiment rotates both projections by the same orthogonal matrix. Reusing the same initial rates preserved logits within 2.67 × 10⁻¹⁵. Independently estimating each rate from Adam left a maximum difference of 0.000027. A short alternative control based on the geometric mean of query and key norms removed the need to know the rescaling. It has no full training result here.

[Multi-step identity](Path.lean) · [Balanced norms](Balance.lean) · [Trajectory audit](Path.log) · [Balance audit](Balance.log). Lean 4.23.0 checked nine statements using standard axioms. The proof assumes transformed gradients and shared rates at each step. It establishes a conditional block update identity. It does not prove convergence or better predictions.

## Protocol and evidence

Two blocks, three heads, width 96, vocabulary 2,046. Each fit used 4,096 windows of 150 next-token targets for four passes, 2,457,600 target exposures in 512 updates with 32 windows per batch. Seeds 71000–71002, common permutations within seed, FP32 CPU. We reused two archived scale-one baselines after matching the first 32 training losses exactly. The other 14 fits include four scale stress tests. AdamW used β₁ = 0.9, β₂ = 0.95, ε = 10⁻⁸, decay 0.01 and global clipping at 1. The learning rate rose linearly to 0.002 over 32 updates and followed a cosine to 0.0002.

We resampled three starts and source units independently while preserving the paired comparisons. Units were six journals for Europe PMC, 82 connected groups for Kubernetes and individual windows for Reuters and BillSum. We used 20,000 draws and Bonferroni-adjusted percentile intervals with 0.025/8 in each tail, separately 0.025/12 for the secondary comparisons. Three starts and six journals limit inference. Individual windows can share documents. These panels are held out of fitting but have informed earlier research. This release contains aggregate evidence, without the underlying text or model weights.

- [Per-start metrics](held.csv) include accuracy, multiclass Brier, 15-bin equal-width top-label calibration error and KL from standard to relative. D means dot and I means learned input angles.
- [Primary tests](tests.csv) and [architecture contrasts](contrast.csv) use nats. The pass column records the numerical rule per row. Only the two shifted sources enter the overall rule.
- [Training savings by pass](learning.csv) · [Scale checks](invariance.csv) · [Restored tensor comparisons](align.csv) · [Rotation experiment](rotation.csv) · [Norm-based control](blind.csv).

Run `python3 check.py` to recompute the eight means and decision from the public scores and reported bounds. Re-estimating intervals requires the original grouped losses.
