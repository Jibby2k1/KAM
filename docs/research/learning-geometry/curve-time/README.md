# When did the learned bends begin to help?

At four points in training, freeze the decoder and replace its nonlinear query corrections with fitted matrices and biases. Then ask how much next-token loss would change if we restored the original curves. The advantage becomes measurable early on familiar sources and grows during training.

![Checkpoint savings and adjusted intervals for four paired query variants](time.png)

**BillSum** showed a sustained benefit at the first measured checkpoint, update 32, in all four variants. **Reuters** did so at 32 in the centered random perpendicular variant and by 128 in the other three. The advantage increased from 128 to 512 in all eight familiar comparisons. Neither Europe PMC nor Kubernetes gave a reliable direction at any checkpoint. These timings identify the earliest sustained measurement in our grid. They cannot date the moment the effect appeared or establish that one variant learned earlier.

## One model in numbers

These are millinats saved per target by keeping the learned curves for the original random perpendicular initialization. A positive number favors the curve. The last column uses ordinary next-token perplexity, lower is better.

| Source | 32 | 128 | 256 | 512 | Final perplexity, curve / fitted affine |
|---|---:|---:|---:|---:|---:|
| Reuters | +0.005 | +0.177 | +0.352 | +0.460 | 38.647 / 38.664 |
| BillSum | +0.028 | +0.147 | +0.266 | +0.495 | 17.116 / 17.125 |
| Europe PMC | +0.001 | +0.027 | +0.032 | +0.053 | 255.203 / 255.217 |
| Kubernetes | +0.001 | +0.040 | +0.052 | −0.019 | 410.894 / 410.886 |

Take Reuters. Perplexity fell from 474.49 to 38.65 during training. At the end, straightening the queries raised perplexity by only 0.018. The model learned a great deal, and the extra predictive contribution isolated by this edit was small.

## Does the gap between samples actually widen?

An uncertain external effect and a clear familiar effect alone cannot establish a difference. In an exploratory follow-up, average the two familiar sources equally, subtract the external benefit and compare that gap at 128 and 512. The final gap was positive across both external comparisons for all four variants. The increase in the gap cleared the adjusted rule for all four Europe PMC comparisons and none of the Kubernetes comparisons.

For the model above, the average familiar gain grew by 0.316 millinats from 128 to 512. Europe PMC grew by 0.026. Subtraction gives a gap increase of 0.290 [0.038, 0.529]. The corresponding Kubernetes estimate was 0.375 [−0.080, 0.760]. These use the natural token mixes. [How predictions are weighted](../matched-sources/) can change this type of conclusion. Source causation remains open.

## What happened to the geometry?

Use a separate batch of training windows to check how well the matrix and bias mimic the curve. In the first block of the same model, the unexplained fraction of squared variation was already 68.6% at step 32 and ended at 67.6%. In the second block it rose from 32.1% to 46.2%. A visibly nonlinear map can exist before it confers much predictive advantage. This descriptive check leaves open which block caused the growing gain because both blocks were edited together.

## Limits and audit

This extends the [endpoint experiment and algebra](../affine-query/) using the same 16 paired starts, first 256 training windows for fitting, next 256 for checking geometry and both blocks edited together. Models trained on 32 windows × 150 targets per update. The four checkpoints correspond to 153,600, 614,400, 1,228,800 and 2,457,600 training targets including repeats. The 1,024 familiar evaluation windows had no exact token-window matches among 4,096 training windows. All panels were previously examined. This measures the cost of a least-squares replacement inside a trained decoder. A separately trained affine model could do better.

We reproduced 32 parent bundles with two training choices each, including intermediate loss histories, curve snapshots, final parameter hashes and endpoint effects. All 25 L4 jobs finished, 15 on Joel Harley and 10 on SPS, totaling 653 GPU-seconds. The registered 128 comparisons use 50,000 paired resamples of starts and windows, journals or Kubernetes groups with 95% Bonferroni adjustment and 13 agreeing starts. Independent code checked all contrasts and intervals. None of the 16 late slope-change tests passed. The exploratory 16 direct gap comparisons use 100,000 draws, their own correction and identical direction criteria.

[Perplexity, NLL and accuracy](metrics.csv) · [Checkpoint and change tests](gates.csv) · [Sustained benefit and residual fractions](timeline.csv) · [Exploratory gaps](gap.csv) · [Figure code](plot.py). CSV losses are in nats. O and P denote random perpendicular and diagonal initialization. N and C denote original and centered training. Geometry values repeat by panel because they use training windows.
