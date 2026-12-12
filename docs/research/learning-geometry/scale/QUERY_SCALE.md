# A query learns the product, then loses it when the units change

The nonlinear query learned a two-input interaction on continuous data. It still predicted far better than affine dot attention when both inputs grew, though it underestimated their joint effect. **Multiplying one input by four and dividing the other by four reversed the loss advantage.** This second change leaves the correct probability exactly the same for every example. Neither shift passed the full [registered rule](PROTOCOL.md).

![Mean logit surfaces and interaction ratios through training](surface.png)

The outlines show the training support. Red means higher log odds for label one. The top rows show averages across 512 streams at fixed h=+1. Below, bars show pointwise 95% normal intervals for the mean, often smaller than the markers. Green marks the target band for individual streams. The decision counts streams in that band, so a mean alone cannot pass.

## What the models saw

Draw independent signs for x, y and h. The first two magnitudes are independent uniforms on [0.5,1.5] and h is a sign. A fresh binary label has log odds xy + 0.6h. Only sampled labels supervise training. Two fixed keys ±1/2 with one-hot values turn a scalar query into these predicted log odds by softmax. The query is an affine skip plus eight bias-free SiLU units. Replacing SiLU with identity gives a parameter-matched affine score. Its interaction is identically zero, even if both matrices move. [Proof and four-unit construction](PROOF.md)

All six models share 512 independent streams and paired starts across optimizers within each law. The score ratio E[xy q]/E[(xy)²] is one at the truth. Recovery requires a ratio in [0.75,1.25] in at least 410 streams and simultaneous lower bounds above 20 millinats for both dot comparisons, under both optimizers. At the observed checkpoints the first joint point-estimate pass on native data came at **256 updates**. Adam already had 495 hits at 128, SGD had 288. Timing between checkpoints is unknown.

## Results after 512 updates

Loss is mean excess log loss over the true conditional law, in millinats per example. Positive gains favor the query. Brackets are approximate simultaneous 95% paired t intervals over 30 final binding comparisons, using 3.2 standard errors. ECE is the mean across streams of the ten-bin absolute calibration gap, weighted by probability mass. Both ECE and probability RMSE are in percentage points. We integrate over all signs and use 12-point Gaussian quadrature per magnitude, so calibration with hard bin boundaries is approximate.

| Panel | Fit | Ratio | Hits / 512 | Loss | Gain over matched affine | ECE | RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Native | SGD | .971 | 512 | 8.53 | 107.62 [107.06,108.18] | 2.53 | 5.55 |
| Native | Adam | .961 | 506 | 11.75 | 104.65 [103.72,105.57] | 3.21 | 6.47 |
| Larger | SGD | .662 | 16 | 43.85 | 572.59 [568.71,576.47] | 6.41 | 8.71 |
| Larger | Adam | .617 | 8 | 52.67 | 565.00 [561.69,568.31] | 7.53 | 9.81 |
| Rescaled | SGD | .375 | 0 | 265.74 | −131.95 [−173.49,−90.41] | 18.85 | 27.45 |
| Rescaled | Adam | .328 | 0 | 165.13 | −30.53 [−50.17,−10.90] | 14.98 | 24.29 |

Both larger magnitudes are uniform on [1.6,2.4]. The gain over simple dot was 106.36 and 103.26 on native inputs, 569.29 and 560.75 on larger inputs, then −138.45 and −37.67 on rescaled inputs, always SGD first. The second loss comparison therefore agrees with the first.

| Excess loss | Simple dot | Frozen features | Query | Ordinary MLP | Supplied product |
|---|---:|---:|---:|---:|---:|
| Native SGD | 114.89 | 42.96 | 8.53 | 8.44 | 2.60 |
| Native Adam | 115.01 | 22.18 | 11.75 | 10.64 | 3.09 |
| Larger SGD | 613.14 | 191.09 | 43.85 | 54.10 | 1.64 |
| Larger Adam | 613.42 | 93.20 | 52.67 | 48.23 | 1.83 |
| Rescaled SGD | 127.29 | 402.28 | 265.74 | 423.06 | 12.93 |
| Rescaled Adam | 127.46 | 627.03 | 165.13 | 259.59 | 15.59 |

Training the inner weights beat a frozen initial map with trained readout on all panels at this budget. The seven-unit biased MLP and query each have 36 parameters. Native gains over the MLP were −0.09 [−0.62,0.44] and −1.10 [−1.85,−0.36]. On larger inputs the direction depended on optimizer. On rescaled inputs the query beat the MLP by 157.32 [106.31,208.33] and 94.46 [58.93,129.99], while both lost to simple dot. Supplying (x,xy,h) won over the query throughout. Its fitted x coefficient can still amplify error under rescaling. On a separate affine law x + 0.6h, native query losses of 3.12 and 3.45 exceeded simple dot's 2.58 and 3.08, with zero interaction hits.

## Why loss and interaction recovery can disagree

An exploratory CPU replay averaged four sign-corrected logits. For each pair of signs a,b, average ab q(ax,by,ab h). The target logit transforms by ab and the panel distribution is unchanged. Convexity therefore guarantees weakly lower population loss. Changing variables shows the xy projection stays exactly the same. This uses knowledge of the law and four evaluations.

On rescaled inputs the average cut excess loss from 265.74 to 44.38 for SGD and 165.13 to 51.44 for Adam with **no change in interaction ratio**. Thus much of the loss was removable by enforcing sign symmetry, even while the product remained too weak. This post hoc check leaves the registered decision unchanged. [Aggregate diagnostic](symmetry.json)

These results concern one synthetic two-key problem and finite training budgets. A residual MLP implements the same query. There is no demonstrated retrieval-specific or text advantage. Global scale invariance is impossible for this architecture with nontrivial input dependence on x or y, yet four units can approximate the target on both bounded shifts. The theorem alone cannot predict these measured failures.

[All checkpoints and intervals](metrics.json) · [Figure script](plot.py) · [SGD mean grids](sgd.npy) · [Adam mean grids](adam.npy)

In metrics.json the means are ordered as excess millinats, interaction ratio, ECE and probability RMSE in unit probabilities for the last two. Gains list mean, lower and upper bounds. Only final binding intervals enter the registered comparison. Run python plot.py with NumPy and Matplotlib to regenerate the figure.
