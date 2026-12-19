# Different paths to the same retrieval rule

**The spline and ReLU both recovered every address on the eight challenge conditions.** Each succeeded across all six starts, even when we mixed the signal coordinates and withheld whole patterns of irrelevant inputs. The spline beat a linear query on fixed keys. Its advantage over ReLU was essentially zero. A learned bilinear dot product was also competitive and reached perfect address recovery earlier in a demanding test.

![Learning curves for the product feature and end-of-training retrieval results in the original and rotated bases](controls.svg)

[All endpoint means](summary.csv) · [Paired contrasts and intervals](contrast.csv) · [Decisions](decisions.csv) · [Learning curves](learning.csv)

## What the reader has to discover

Two requests arrive together. They must use opposite addresses in a private two-entry memory. For the first request the correct address is the product of two signs, A and B. Each source independently sets which address contains which value. An observed answer agrees with its stored value 80% of the time. Recovering every key therefore means 80% expected answer accuracy and an optimal log loss of 0.500402 nats per output.

A third sign is an unreliable shortcut. During training it agrees with the correct address either 87.5% or 50% of the time. During the primary tests that probability is 50% or 12.5%. Five other signs are noise. Of their 32 possible patterns, we reserved four opposite pairs exclusively for evaluation. Neither member of a reserved pair appeared in training or calibration.

In one condition the reader observes the signs directly. In the second, a single random orthogonal matrix mixes all eight signs before the reader sees them. The same matrix is used in all splits. This tests learning in an unfamiliar coordinate system. It does not test changing coordinates after training. The oracle alone reads the original product. Each one-bit reference reads only the sign of one supplied coordinate, including after rotation.

The test contains 192 independent generated sources, each with 16 pairs, giving 3,072 assignments and 6,144 output positions. Every condition reuses those same sources. The 96 training and 48 calibration sources use separate random streams. Readers take 128 full-batch Adam updates and share 88 parameter slots and six initializations. We calibrate one positive scale on the final assignment margin using ordinary observed log loss on the calibration sources. Scales change probabilities while preserving rankings. Computation and effective function dimensions differ.

## Why the linear reader fails and the hinges agree

The partner keeps A and reverses the other signs. Subtracting two affine scores therefore cancels A. This also holds after any common linear rotation. Without using A, a linear fixed-key reader cannot adapt its response to B when A changes. The bilinear alternative allows both factors of a dot product to depend on the input. It can represent the product directly through learned projections. This comparison concerns one paired assignment layer.

Let z be a learned projection, a a linear coefficient, and b a coefficient between −1 and 1. Each spline term has an exact ReLU form

$$a z + b|z| = (a-b)z + b\,\mathrm{ReLU}(2z).$$

Doubling the input projection and using linear coefficient (a − b)/2 preserves the coefficient bound and the number of parameters. Conversely, a ReLU term becomes a spline term with coefficients a + b/2 and b/2. The two readers have the same function class. Their gradient updates can differ. Converting every saved spline and ReLU reader to the other form on the full binary cube changed unnormalized margins by at most 7.11 × 10⁻¹⁵. This check was added after the decisions.

## What changed during learning

The upper panels measure how strongly the assignment margin d follows the correct product U = AB. We evaluate all 256 sign patterns with equal weight. The fraction of squared magnitude explained by U is E[dU]² / E[d²]. A large fraction can also arise from following the opposite direction. We therefore measure key recovery separately.

With the strong shortcut in training and the reversed shortcut in testing, mean address recovery changed as follows. The checkpoint comparison is descriptive. Final decisions always use update 128.

| Reader | Original, step 32 | Original, step 128 | Rotated, step 32 | Rotated, step 128 |
|---|---:|---:|---:|---:|
| Linear dot | 12.89% | 12.89% | 12.89% | 12.89% |
| Spline | 99.07% | 100% | 94.95% | 100% |
| ReLU | 25.43% | 100% | 27.05% | 100% |
| Bilinear dot | 100% | 95.82% | 100% | 98.26% |

The bilinear reader reached 100% in every start by step 32 in these two cells. Some fits later lost correct addresses. This rules out inability to represent the correct rule as the sole explanation for those errors. The trajectories alone cannot identify why training moved away from it.

## Decision and uncertainty

The [frozen plan](PLAN.md) required at least 0.01 nats saved per output and five percentage points more key recovery against each comparator, positive adjusted lower bounds and at least five positive starts. All checks also had to pass separately in both bases, both training regimes and both challenge shifts. The spline passed **zero of eight complete decisions**.

* Against ordinary linear dot, the spline saved 0.191–0.535 nats and gained 37.30–87.11 percentage points. All comparisons with the linear reader trained on key labels and both one-bit rules passed as well.
* Against ReLU, savings ranged from −0.000631 to +0.000096 nats. Key recovery tied throughout. Neither criterion passed in any cell.
* Against bilinear dot, savings ranged from 0.002070 to 0.033220 nats. Only the two original-axis, skew-training loss checks passed. Address gains of 0.25–4.18 percentage points fell below the required five in every cell.
* Removing memory, swapping its values under unchanged truth, and erasing A before rotation all hurt the spline in every challenge cell. Flipping A while keeping the other signs fixed changed every spline and ReLU decision in the correct direction. Erasure introduces an input outside training support.
* The sham auxiliary loss, the kernel loss and explicit supervision on the spline also yielded 100% key recovery. These diagnostics show no additional address improvement at this ceiling.

For example, under rotation, skewed training and reversed test shortcuts, the spline saved 0.534861 [0.522331, 0.547060] nats against the linear reader. It saved −0.000515 [−0.000670, −0.000372] against ReLU and 0.011543 [0.009526, 0.013637] against bilinear dot. Only three starts were positive against bilinear dot in that cell. The intervals use 60,000 shared whole-source bootstrap draws with paired starts averaged first and Bonferroni tails across 120 endpoints. They condition on the fitted readers, nuisance partition and one rotation. They do not measure variability over retraining or alternative generators. A zero-width interval from perfect observed agreement gives no guarantee on other inputs.

## Reading and reproducing the tables

The first arm letter identifies linear dot D, spline S, ReLU R or bilinear dot B. The second identifies ordinary loss O, a paired kernel criterion K, supervised key loss G or sham criterion J. The primary comparison is SO against the specified controls. The high-shortcut held panel is descriptive. The [summary](summary.csv) gives calibrated expected and sampled log losses, key and answer accuracy, probabilities and intervention scores. The [learning table](learning.csv) gives unscaled means and start ranges. The [contrast table](contrast.csv) uses positive differences for a spline improvement.

The independent [audit](audit.log) reconstructed the generators and rotation, 384 initial losses, gradients and updates, 384 scale choices, 2,488,320 source-level values and all resampling decisions. Maximum absolute source-level error was 8.89 × 10⁻¹⁶. Post-decision checks rebuilt all [8,064 checkpoints](paths_check.log) and [2,688 geometry records](geometry_check.log).

To reproduce from code, use Python 3.12, NumPy 2.3.5 and CPU PyTorch 2.7.1. In a clean directory containing the scripts, PLAN.md, LOCK.sha and CODE.sha, run `bash run.sh`, then `python3 check_geometry.py`, `python3 check_paths.py` and `python3 figure.py`. The figure needs only the standard library, summary.csv and geometry.csv. Raw training states and source-level arrays can be regenerated locally. This generated experiment supplies no direct evidence about natural language pretraining, other architectures or a general advantage for spline attention.
