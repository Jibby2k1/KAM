# Why did the spline learn the retrieval rule sooner?

**Most of the early gap came from the strength of the absolute-value term.** In a paired synthetic retrieval task the spline found 89.00% of correct addresses after 32 updates. ReLU found 20.70%. By update 128, ReLU reached 100% and the spline averaged 99.71%. This is evidence about when a particular training procedure learns a rule. All four readers can represent it.

![At update 32 restoring the absolute-value strength adds 54.8 points and removing an extra linear term adds 13.5. The gap closes by update 128.](dynamics.svg)

[Four-reader summary](summary.csv) · [Learning curves](curve.csv) · [Paired intervals](contrasts.csv) · [Frozen design](PLAN.md)

## The test

Two requests arrive together. The correct address for the first is the product of two signs, and its partner needs the opposite address. Each memory holds two opposite signs with private orientation. Answers agree with their stored values 80% of the time. During training a shortcut points to the correct address 87.5% of the time. At evaluation this falls to 12.5%. Early in training all four readers approach that low score. They then learn the product at different rates.

Each training panel has 96 fresh sources with 16 pairs each. A random rotation mixes both relevant signs, the shortcut and five irrelevant signs. The same rotation applies at testing. We repeat the experiment in 24 independently generated panels, each with its own rotation, nuisance partition and six new starts paired across all four readers. We evaluate all 256 binary patterns with their exact reversed probabilities. The main test includes both familiar and unfamiliar patterns. On the eight noise patterns absent from each training panel, the spline and ReLU recover 88.23% and 21.15% at step 32.

## Changing one ingredient at a time

Each reader keeps a free linear term. For a learned projection z, its contribution to the score is

$$a z + \tanh(b)\big(\lambda |z| + \mu z\big).$$

ReLU equals half the absolute value plus half the input. This identity lets us change either coefficient independently. Each reader has 88 trainable slots, the same ordinary log loss and the same Adam updates. The free linear term can absorb the extra slope, and a rescaled projection can compensate for a smaller absolute-value coefficient. The parameters used to reach the same function differ.

| Reader | λ | μ | Keys at 32 | Loss at 32 | Keys at 128 | Loss at 128 |
|---|---:|---:|---:|---:|---:|---:|
| Spline, S | 1 | 0 | 89.00% | 0.5740 | 99.71% | 0.5057 |
| Full + linear, M | 1 | 0.5 | 76.53% | 0.6377 | 99.71% | 0.5059 |
| Half only, H | 0.5 | 0 | 35.24% | 0.8246 | 100% | 0.5052 |
| ReLU, R | 0.5 | 0.5 | 20.70% | 0.9319 | 100% | 0.5057 |

Loss is expected negative log likelihood in nats per output, without calibration. Perfect address recovery can still leave probability errors. The optimum is 0.5004 nats.

The prespecified step-32 gap was **68.30 percentage points [62.92, 73.17]**. To split it fairly, we average each change over both settings of the other factor.

* Restoring full absolute-value strength added **54.79 points [49.59, 59.88]**. This averages S−H and M−R.
* Removing the extra linear term added **13.50 points [10.85, 16.01]**. This averages H−R and S−M.
* Both contributions were positive in all 24 panels. The first exceeded the second by **41.29 points [34.95, 47.52]**. Their interaction was −2.07 points [−8.68, 3.41], too uncertain to rule out an interaction of practical size.
* At step 128 the spline trailed ReLU by **0.29 points**. The spline-minus-ReLU interval [−0.722, −0.009] falls within the prespecified ±5-point agreement margin.

## What happens at the first update?

The branch starts with b = 0. All readers make the same predictions. Let g be the spline gradient for b and h the common gradient for a. Since the slope of tanh is one at zero, the initial gradient for b is exactly λg + μh.

Adam's first update is proportional to the gradient divided by its absolute value plus a small constant. Halving a gradient by itself barely changes that update. Yet halving λ also halves the amount of absolute value contributed by the updated parameter. The root mean square of λ tanh(b) after one update was 0.02999 at full strength and 0.01500 at half strength. Adding the coupled linear term changed 39.24% of initial branch gradient signs for ReLU relative to the spline.

By update 32, the product explained 75.38% of the spline's squared assignment margin across the uniform cube, versus 8.10% for ReLU. These measurements identify initial changes and a later difference in the learned function. They do not establish that the first update alone causes the later gap.

## How firm is the result?

We averaged six paired starts within each panel before drawing 60,000 whole-panel bootstrap samples. The intervals use Bonferroni-adjusted percentile tails across 18 contrasts, nine at each of two checkpoints. The prespecified primary comparison and both main effects exceeded five points with positive lower bounds and at least 18 positive panels. Inference covers this generator, optimizer and training budget. It does not establish an advantage in natural language pretraining.

The [independent audit](audit.log) reconstructed all 576 initial gradients and updates, all 6,336 saved evaluations, and every interval and decision flag. The maximum absolute difference on saved measures was below 8 × 10⁻¹⁵. To reproduce in a clean directory, copy the scripts, PLAN.md, LOCK.sha and CODE.sha. Use Python 3.12, CPU PyTorch 2.7.1 and NumPy 2.3.5. Run `bash run.sh`, then `python3 summary.py` and `python3 figure.py`. The [figure script](figure.py) also runs directly on curve.csv and contrasts.csv using the Python standard library.
