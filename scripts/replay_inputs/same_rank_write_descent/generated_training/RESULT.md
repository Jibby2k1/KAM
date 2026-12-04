# Pairing selects a useful value update only while the reads keep their meaning

On the invented same-pairing panel, the paired cross-moment basis improved held half squared loss by **0.05052** relative to the centered marginal covariance basis, with a simultaneous 95% interval **[0.04965, 0.05140]**. Rotating the two held read coordinates 90° with residual targets fixed reversed the comparison to **−0.05041 [−0.05129, −0.04954]**. Each sign held in all 12 fits. The four fixed checks passed. [Prospect](PROTOCOL.md) · [Aggregate](grade-primary/generated-training.safe.json)

![Held same-rank value update under matched versus shifted feature pairings](../../../../docs/demo/media/held-value-basis-trajectories.png)

| Terminal contrast in held benefit | Estimate | Simultaneous 95% interval | Positive / negative fixed fits |
| --- | ---: | ---: | ---: |
| Same pairing, paired moment minus marginal covariance | +0.050523 | [0.049649, 0.051398] | 12 / 0 |
| Same pairing, paired moment minus random complement | +0.038964 | [0.038259, 0.039669] | 12 / 0 |
| Rotated reads, paired moment minus marginal covariance | −0.050415 | [−0.051289, −0.049540] | 0 / 12 |
| Difference between same and rotated paired-minus-marginal effects | +0.100938 | [0.099209, 0.102667] | 12 / 0 |

All arms used the same starting function, rank-two effective map and four trainable coefficients. The numbers below are reductions from each view's common initial half squared loss (2.26173). Positive values favor the trained map. Zeros are the reported precision for effects near floating-point noise. The age-zero effect is exactly zero by definition.

| Held input | Basis | Step 1 | Step 2 | Step 4 | Step 8 | Step 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Same pairing | Parent span | 0 | 0 | 0 | 0 | 0 |
| Same pairing | Marginal covariance | 0 | 0 | 0 | 0 | 0 |
| Same pairing | Paired moment | +0.02760 | +0.03983 | +0.04810 | +0.05040 | +0.05052 |
| Same pairing | Random complement | +0.00622 | +0.00907 | +0.01098 | +0.01153 | +0.01156 |
| Rotated reads | Parent span | 0 | 0 | 0 | 0 | 0 |
| Rotated reads | Marginal covariance | 0 | 0 | 0 | 0 | 0 |
| Rotated reads | Paired moment | −0.00547 | −0.01496 | −0.03101 | −0.04590 | −0.05041 |
| Rotated reads | Random complement | −0.00123 | −0.00343 | −0.00685 | −0.01013 | −0.01111 |

At the common start, the covariance span and parent span recover less than \(2\times10^{-31}\) of the paired gradient's squared norm. The paired span recovers one to numerical precision. The equally sized random complement recovers 0.2348 on average across the 12 fixed orientations, with a range of 0.0550–0.5333. The maximum difference between analytic and autograd coefficient gradients was \(5.56\times10^{-17}\); no update triggered clipping. The aggregate retains per-fit geometry, all held means and all pointwise intervals. Uncertainty resamples the 128 whole held families per fixed fit, tying both views and all arms and ages together. It conditions on these fixed fitted trajectories.

## Causal construction

The large marginal rows have opposite frozen read signs at the same target covector, so they disappear from the cross-moment that actually drives the shared map. A third of each input axis's rows carry the coherent pairing. In the paired span the exact unregularized least-squares coefficient for each axis is therefore its informative amplitude coefficient divided by three. The projected gradient basis accesses both columns. The random basis accesses only a fraction. The 90° shift gives the learned columns different residual targets while preserving the original stock prediction on the newly presented input. The near-optimal original correction then adds energy in the wrong residual direction. This is a test of changed feature–target pairing, separate from the exact coordinate invariance that holds when the model is transformed along with its input axes. The finding is about the declared generated loss and fixed intervention. [Exact descent and cancellation](../formal/VERIFICATION.md)

## Replay

The registration digest is `40d040fc9c531a14157af6a25b8197e1ba726726fbfb083f82f3e6dda446b9f3`. Two independent runs match byte for byte for all twelve per-fit archives and their fit seals, hash `8559ab794327d6d7fec6b971543d85877671ef2d7348e0bdce8597357869cd0f`. After both locks, each independent held grade reproduced result digest `dcd4b797cb1a42a2630d36f22d54e9943e0c5ffb32cfac53e760bf8a21075fd3`. The dependencies are PyTorch 2.10.0 and NumPy 2.4.6. The score script uses only invented arrays and refuses an unpinned fit archive. [Runner](run_generated.py)

```sh
python -B run_generated.py fit --protocol PROTOCOL.md --output fit-copy
python -B run_generated.py grade --protocol PROTOCOL.md --fit-dir fit-copy \
  --fit-sha256 8559ab794327d6d7fec6b971543d85877671ef2d7348e0bdce8597357869cd0f \
  --output grade-copy
```
