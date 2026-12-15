# Do the bends help the model read context?

Training with a learned spline and then switching it off gave the lowest average loss of three conditions on a narrow slice of technical reports. Training with the spline and keeping it active had no clear advantage over dot. This suggests separating the role of an extra feature during learning from the effect of using it at prediction time. The comparison cannot establish why the remaining weights adapted.

![Nine paired comparisons of training and removing spline features](bends.png)

## Two questions about the same models

Each cell crosses one of three initializations with one of three example orders, matching the [dot experiment](../starting-weights/). A, B and C denote seeds 71000 through 71002. Each model trained for 512 updates over four passes of 4,096 windows. In two blocks the spline model takes pairs of query coordinates, projects them onto two directions, takes absolute values and adds learned multiples along output directions. It learns input angles and amplitudes, adding 384 parameters. The signed identity path remains. Removing the bends zeroes only that added path at inference. Restoring it reproduced the original scores exactly.

On 2,031 next-token predictions following punctuation in PNNL reports, training with splines saved **0.231 millinats** relative to dot [−0.788, +1.210], positive in five cells. Switching the spline off after training saved **3.309 millinats** relative to leaving it on [2.335, 4.305], positive in seven. The latter comparison was exploratory. The grid reuses starting weights and training orders. These nine cells are dependent.

The [primary comparison](results.csv) used 20,000 paired bootstrap draws over 728 proxy title families with four Bonferroni-adjusted intervals. The extra removal and routing checks use descriptive 95% intervals from 10,000 family draws. All intervals condition on the fitted models. These reports were previously examined and held out from decoder training. The findings concern 56-token prefixes ending in punctuation. A claim about general language modeling would need fresh ordinary text and matched parameter controls.

## How to see an interaction

Consider prefixes A and B ending in different punctuation. Exchange their final tokens. This gives four inputs. If the effect of switching punctuation is the same for both earlier strings, the difference of those effects is zero. A linear function of an additive input always has this property. A spline can break it. For example, start at zero, add 0.6 for either feature, and apply max(0, x − 1). Only the combined input crosses the knot. Its response is 0.2. Other components of a transformer can create interactions too.

[Lean proof](Bend.lean) · [Axiom audit](Bend.log). The four results establish affine cancellation, the one-corner hinge response, the orthogonal decomposition below and the condition for a correction to reduce squared residual error. The last result requires alignment large enough to offset the squared size of the correction. It concerns squared error, with no implication for convergence or log loss.

For each of four forecasts take square roots of token probabilities, average over orders and call the vectors a, b, c, d in row order. The squared norm of (a − b − c + d)/4 measures interaction. The analogous contrasts with signs ++−− and +−+− measure earlier text and punctuation. Their energies sum to the mean squared distance from the quartet center. Sum over pairs before taking ratios.

We sampled one prefix per family without using targets and paired families once. All 90 same-token exchanges had exactly zero token and interaction energy. Among the other 274 pairs, interaction accounted for **2.232%** of forecast variation for dot and **2.249%** for spline. The difference was 0.017 percentage points [0.006, 0.027]. Removing bends cut the spline’s absolute interaction energy by **3.13%** [2.52%, 3.79%]. Centering logits and scaling to unit length gave a 4.25% reduction. Intervals resample the disjoint pairs. The swapped text can be unnatural. We scored loss only on intact text. A change in interaction and a change in loss under the same intervention do not establish mediation.

## How stable are the differences?

For each prefix, average square-root forecasts over orders and subtract the mean across starts. What fraction of this start variation remains after subtracting a separate mean for each punctuation type? Dot left 21.92% and spline 22.06%. The increase of 0.144 points [0.066, 0.227] missed our one-point threshold. Estimating those punctuation means on other families explained 76.51% and 76.37% of the respective start variation. When no other family supplied the token we used the global mean from other families. These percentages describe differences between runs, not accuracy.

## Would an expert router help?

An oracle that knows the answer and chooses between native and removed for every fit and position could save 10.47 millinats over the best constant. Requiring the same decision across fits reduces that to 6.04. Choosing on the four fits sharing neither starting weights nor order with the target fit saves only 0.84 [0.17, 1.54]. This still uses the true answer on the same event. An equal probability mixture lost 1.50. The vote missed the exploratory one-millinat threshold. Against dot, the corresponding vote saved 0.17 [−0.41, 0.56]. These checks concern frozen predictors and leave jointly trained experts open.

[Cell losses in nats](cells.csv) · [Edit effects](effects.csv) · [Routing scores in millinats](route.log) · [Figure code](plot.py)

## The effect reverses on news

Would switching off the learned bends help on ordinary text? We evaluated every target in four previously opened panels, with the three original diagonal runs. **Removal helped in technical text and hurt on Reuters in all three runs.** BillSum was inconclusive. A universal switch-off rule failed.

| Panel | Targets per fit | Savings from removal vs native | Savings from removal vs dot |
|---|---:|---:|---:|
| Europe PMC abstracts | 38,400 | +1.39 [0.14, 2.52] | +1.40 [0.53, 2.77] |
| Kubernetes | 15,000 | +2.62 [1.78, 3.55] | +1.68 [0.40, 2.82] |
| Reuters | 76,800 | −1.19 [−1.89, −0.45] | −0.02 [−0.77, 0.65] |
| BillSum | 76,800 | −0.71 [−1.74, 0.61] | −0.42 [−1.63, 1.07] |

Positive values mean lower loss after removal, in millinats per token. On Reuters the native spline saved 1.16 [0.81, 1.52] over dot. We verified every native window loss against archived scores. [All 12 contrasts in nats](contrast.csv) use 20,000 paired draws over three starts and journals, Kubernetes groups or individual news and bill windows, with Bonferroni adjustment. Only six journals, three starts, previously used calibration windows and possible dependence between windows limit inference. This secondary analysis cannot separate subject matter, training overlap in style, confidence and vocabulary. It does establish that the direction found after punctuation is unsafe to assume elsewhere.
