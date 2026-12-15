# Two opposite predictions can be equally certain

On a controlled memory task, distance from the group center ranked predictable inputs above uncertain ones **99.3%** of the time. A shared linear direction reached **52.3%** on the same rankings. When we applied the distance test to natural training pairs in separate language models, it scored **50.6% and 50.5%**. We can demonstrate a geometry the decoder learns under supervision. We have no evidence yet that this statistic generally tracks uncertainty in ordinary pretraining.

![The geometry of a controlled two-answer task at initialization and after training](distance.png)

## Read the picture

Four inputs share a final token. Two always lead to a particular answer, one each. The other two have equal odds of either answer. The center is the average final hidden vector over the four inputs. Each point shows its displacement from that center. Horizontal position is the signed projection on the difference between the two answer rows in the output matrix, normalized to unit length. Vertical position is the length of everything perpendicular to that direction. By Pythagoras, distance to the origin preserves the full 96-dimensional distance to the group center.

Each group gets its **own horizontal axis** using the two known answers. The plot stacks those local views. It cannot establish that all groups use one shared axis. The distance calculation needs the four states but no answer identities. The reference using a second forward pass with attention to the first token blocked needs only the input itself.

Consider four states on a line at −2, 0, 0, +2. A signed linear score increases toward one of the two certain cases and away from the other. Absolute distance separates both. The experiment checks how well this intuition describes learned states.

## What changed during learning?

We selected 512 terminal tokens, four different preceding tokens and two possible continuations per group from training text. We reassigned labels to create a known rule. Each two-token input occurs twice per epoch. We exchanged the predictable and uncertain roles in a second training run, preserving every input, next-token total and adjacent pair count. Three paired initializations, three query designs and two assignments gave 18 CPU fits. Both assignments are **training tasks**. The only held groups in the linear comparison are held out of probe fitting.

| Dot update | Expected top one | Nats per target | Entropy gap on the two answers |
|---:|---:|---:|---:|
| 0 | 0.02% | 7.801 | 0.000 |
| 32 | 5.96% | 5.734 | 0.000 |
| 128 | 66.46% | 1.365 | 0.069 |
| 256 | 74.72% | 0.512 | 0.378 |
| 512 | 75.00% | 0.374 | 0.608 |

Half the inputs are predictable. On the other half even a perfect forecast guesses correctly only half the time. The accuracy ceiling is 75% and the log-loss floor is log(2)/2 ≈ 0.347 nats. By update 256 accuracy was nearly saturated while the probability forecasts kept improving. The final loss includes 0.017 nats for assigning mass outside the two answers. Blocking the first token reduced accuracy to 49.87% and increased loss to 1.075. With only the final token the two roles have the same state within each group, so a zero entropy gap is mathematically required.

The entropy of the full forecast was 0.697 nats higher on uncertain inputs [0.690, 0.704]. Renormalizing over just the two options gave 0.608 [0.604, 0.612]. Both cleared the preregistered thresholds. Ordinary dot, matched linear and spline queries all reached 75%, with endpoint losses 0.37434, 0.37404 and 0.37440. The spline failed its advantage test.

## What can we read from a state?

We compare the two predictable cases with the two uncertain cases in each group, four rankings per group with ties worth half. We averaged both assignments and three starts. The signed ridge direction used four folds by terminal token, with group-centered features. The two distance tests followed the failed shared-direction test. The matched rankings and residual analysis were exploratory.

| Ranking statistic | Dot accuracy |
|---|---:|
| Signed shared probe | 52.30% |
| Absolute shared probe | 58.89% |
| Distance to masked state | 78.36% [76.61, 80.10] |
| Distance after removing local answer axis | 83.02% |
| Distance to group center | 99.28% [98.91, 99.58] |

Both distance tests cleared their controls including within-group shuffled labels. At initialization both averaged 50% across the reversed assignments. Removing the local answer component of each centered state raised loss to 0.732. A same-length edit perpendicular to that axis gave 0.375. Removing that component forces the two-answer log odds to be constant within each group by construction. This localizes an output effect but cannot identify an upstream uncertainty circuit.

## Does this happen in ordinary text?

For each [language model training mixture](../training-crossover/), we grouped naturally occurring two-token prefixes by exact training frequency and final token. Within groups of at least four prefixes we asked whether the case with lower empirical next-token entropy had the larger radius. Each comparison uses two-token inputs in isolation. We averaged comparisons within group, groups within terminal token, then paired starts and branches. These are opened training prefixes with empirical labels, not independent test documents.

| Mixture | Groups | Final tokens | Comparisons | Radius | Mask distance | Lower model entropy |
|---|---:|---:|---:|---:|---:|---:|
| ACL + Reuters | 2,454 | 939 | 118,839 | 50.59% | 50.36% | 50.85% |
| ACL + BillSum | 2,360 | 936 | 104,449 | 50.53% | 51.46% | 50.76% |

All primary intervals included chance. Counting distinct continuations or removing duplicated training slots from the label calculation gave the same decision. In another comparison of 418 identical pairs with equal frequency across mixtures but different continuation counts, the model trained with more types had 0.038 nats higher predictive entropy [−0.065, 0.144]. That was inconclusive. Exposure, supervision, group balance, preceding context and label noise differ between the controlled and natural experiments. These results cannot isolate which difference matters.

## Evidence

We used 20,000 paired bootstrap draws of starts and groups (terminal IDs for natural tests), conditional on these tasks. We adjusted the two-sided tails across seven controlled comparisons, four distance contrasts and twelve natural contrasts within their respective families. Three starts limit inference. We verified assignment totals, restored masks, checked the plotted decomposition in 96 dimensions and independently recomputed 167 natural groups for one fit per mixture.

[Learning curves](metrics.csv) · [Paired tests](tests.csv) · [Interventions](readout.csv) · [Ranking checks](ranking.csv) · [Distance intervals](radii.csv) · [Natural groups](natural.csv) · [Identical pairs](trajectory.csv) · [Four Lean statements](Crossover.lean) · [Axiom audit](Crossover.log)

D denotes dot attention, A the linear branch and I the projected spline. The Lean statements cover marginal arithmetic, cancellation with a shared final state, the binary loss floor and separating mass from conditional loss. They do not imply learning or transfer.
