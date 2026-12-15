# The projection mattered more than the offset

In these small decoders, **learning the projections while leaving their offsets fixed stayed within our practical tolerance in all 32 comparisons** with the fully learned version. This held both when the offsets were zero throughout training and when we stopped updating them at step 128.

![Every adjusted comparison of fixed offsets with fully trained curves lies inside the tolerance](equivalence.png)

The threshold was fixed before scoring at ±0.1 millinat per target, roughly ±0.01% perplexity. It is an engineering choice for this experiment. There are 32 comparisons because we tested two training schedules, four samples and four model variants. They share starts and data. They are not independent replications.

## A small effect can be detectable

On Reuters, training from initialization with random perpendicular directions and centering, fixing offsets at zero raised loss by 0.0242 millinats per target. The adjusted 95% interval was [0.0039, 0.0599]. All 16 starts agreed. This result clears both the test for an effect and the test for practical equivalence. The whole interval lies above zero and below 0.1.

Across both schedules five of 32 comparisons detected a cost of fixing offsets. All five were on Reuters. The most extreme interval endpoints across the 32 were −0.0776 and +0.0599, rounded outward. These statements apply to the named comparisons. They do not establish that deleting the offset from an already trained model is harmless.

## Separating the two ways to move a bend

Each two-dimensional plane sends the correction W (|Vq + b| − μ) to its query. We controlled V, the two projection rows, and b, their two offsets. W and the rest of the network could always learn. V can change scale as well as orientation. With a nonzero fixed b, changing the length of a row can also move a boundary. With b fixed at zero the boundaries stay through the origin in the local query plane.

![Paired loss savings from updating the offsets alone or the projection alone, and the direct difference](offsets.png)

The right column subtracts the projection benefit from the offset benefit. Negative favors the projection. On Reuters and BillSum the projection won the head-to-head comparison in **all 16 familiar cells**, even though both single-release alternatives were often close to full training. The corresponding external comparisons did not clear the test.

| When constraints start | Reuters advantage of projection over offset | BillSum advantage |
|---|---:|---:|
| Initialization | 0.058–0.066 | 0.062–0.074 |
| Update 128 | 0.023–0.025 | 0.027–0.031 |

Entries are ranges of mean savings in millinats over four variants. No interaction test established that learning V changes the marginal value of learning b. The [coordinate proof](../bend-coordinates/) shows why differences in optimization are plausible even when the model families can describe the same scores. All endpoint projection matrices we checked were invertible. The worst condition number was below 1.32.

## The smaller implementation

For a frozen invertible V replace the upstream query by Vq, each key by V⁻ᵀk and the output map by VW. We can now evaluate an ordinary coordinatewise absolute value with an offset. This folds 384 coefficients into the surrounding weights. The implementation had 636,318 parameters compared with 636,702 in the explicit paired model and 635,742 in dot. The fixed-offset arms above kept the full tensors and restored the constrained entries after each optimizer step. Their results do not establish a saving in training time or storage.

The folded and explicit models started with logits matching within 1.1 × 10⁻⁶ on the checked GPU inputs. We separately masked the frozen V gradients before global clipping in the explicit model to match which parameters could affect the clip. In the folded coordinates, ordinary AdamW produced uncertain differences against this control. **None of the 16 folded comparisons showed superiority or met the equivalence tolerance.** The initial equality cannot certify equal training.

We tested an optimizer control in 16 short double-precision CPU runs. We ran the forward and backward passes on the folded model, transformed the gradients back to the original coordinates, then applied the original clipping and AdamW update with V fixed. Over 192 steps the maximum weight discrepancy from the explicit masked reference was below 2.5 × 10⁻¹³. Running AdamW directly in folded coordinates led to a maximum logit discrepancy of 0.271. This is a comparison of trajectories with 12 updates per fit and a constant 0.002 learning rate. The transported control retained the original state. It does not measure generalization.

## Ordinary prediction

Reference variant with random perpendicular initialization and original training. Perplexity is the exponential of mean token loss over 16 starts. The single-release conditions here begin at initialization.

| Sample | Dot | Matched affine | Offset only | Projection only | Fully learned | Folded |
|---|---:|---:|---:|---:|---:|---:|
| Reuters | 38.696 | 38.674 | 38.649 | 38.647 | 38.647 | 38.677 |
| BillSum | 17.144 | 17.137 | 17.117 | 17.116 | 17.116 | 17.127 |
| Europe PMC | 255.297 | 255.361 | 255.208 | 255.202 | 255.203 | 255.487 |
| Kubernetes | 410.729 | 410.887 | 410.887 | 410.888 | 410.894 | 410.277 |

The projection-only model beat dot on seven of eight familiar comparisons and the matched affine model on two. No superiority test passed on Europe PMC or Kubernetes. We cannot recommend changing a general pretraining architecture on this evidence.

## Evidence and controls

All 25 single-L4 HPG jobs completed, 16 on Joel Harley and nine on SPS, totaling 2,423 GPU-seconds. All 32 bundles reproduced the saved parent controls, including common training histories, optimizer and parameter digests and evaluation results. Each complete path used 512 AdamW steps of 32 windows with 150 predicted tokens each. The later factorial branches cloned the same optimizer and model at update 128. Independent calculations reproduced all 192 metric rows and 320 tests.

The paired bootstrap resampled 16 starts and units within each previously examined panel. We used 512 Reuters windows, 512 BillSum windows, 256 Europe PMC windows in six journals and 100 Kubernetes windows in 82 groups. We used 100,000 draws and a 95% Bonferroni adjustment over 320 contrasts. Superiority required the interval to exclude zero and 13 agreeing starts. Equivalence required the whole interval inside the tolerance. Shared language and the small number of journals limit broader inferences.

[Scores and calibration](metrics.csv) · [Tests](gates.csv) · [Equivalence decisions](equivalence.csv) · [Conditioning](singular.csv) · [CPU optimizer check](transport.csv) · [Factor plot](plot.py) · [Interval plot](equivalence_plot.py)

CSV loss units are nats per target. A-B is loss of A minus loss of B. ON and OC are random perpendicular starts with original and centered training, PN and PC are diagonal starts. The baseline fixing both V and b is dictionary from initialization and lines after 128. The single-release arms are startO and startV from initialization, offset and projection after 128. Masked excludes V from clipping. Free learns both. The interaction is the benefit of learning offsets with V trainable minus that benefit with V fixed.
