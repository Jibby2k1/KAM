# When does shuffling change the gap?

Reordering 384 batches early changed the final loss gap between radial and dot 18.5 times as much as the same relative shuffle late on grants and 13.9 times as much on meetings, measured by root mean square displacement. The scheduled learning rate averaged 10.72 times higher early. The result measures sensitivity under this schedule.

[Explore the paired trajectories](https://www.raulv.dev/KAM/shuffle-lab.html)

![Changes in final loss compared with the unchanged order](split.png)

## How much did the comparison move?

The early window passed all four tests. Each start averaged over orders and each order averaged over starts showed greater early sensitivity for each metric on both panels. The last column gives the early minus late **mean squared** change, with adjusted 95% intervals. Loss is scaled to millinats per target and log rank by 1,000 before squaring.

| Panel | Measure | Early RMS | Late RMS | Early larger | Squared difference and interval |
|---|---|---:|---:|---:|---:|
| Grants | Loss | 4.717 | 0.255 | 23/24 | 22.18 [6.64, 41.16] |
| Grants | Log rank | 3.124 | 0.251 | 23/24 | 9.69 [2.53, 20.20] |
| Meetings | Loss | 8.902 | 0.639 | 24/24 | 78.84 [33.97, 149.72] |
| Meetings | Log rank | 6.540 | 0.455 | 22/24 | 42.56 [17.25, 80.41] |

The typical change in the gap is larger than the signed mean change. On grants, the original 8.84 millinat advantage became 10.14 after the early shuffle and 8.81 after the late one. On meetings, 28.33 became 30.32 and 28.45. The experiment did not select a better curriculum.

## Where did the sensitivity come from?

Both models moved more under the early intervention. Their relative direction mattered too. The last column is the share of the sum of individual mean squares canceled by the cross term. It is a descriptive quantity, computed before rounding.

| Panel | Window | Dot RMS | Radial RMS | Canceled |
|---|---|---:|---:|---:|
| Grants | Early | 2.809 | 3.867 | 2.6% |
| Grants | Late | 0.493 | 0.583 | 88.9% |
| Meetings | Early | 6.594 | 6.844 | 12.3% |
| Meetings | Late | 0.409 | 0.714 | 39.7% |

All 48 unchanged fits reproduced the [original grid](../training-order/README.md) exactly. All 96 interventions matched their control histories up to the change, including the parameter digest just before the late window. Eight L4 jobs used 5,488 GPU seconds. Independent indexing reproduced the primary estimates and bounds. Exhaustive enumeration agreed on every interval sign.

## What changed?

Reorder 384 intact minibatches in the first epoch. The early shuffle affects updates 129–512 and the late shuffle affects 641–1,024. For each of four original orders, both windows use the same relative permutation without fixed points. All 32 examples stay together in every minibatch. The examples, starting weights, optimizer, learning rate schedule and second epoch are unchanged within each comparison. The models train for 2,048 updates with ordinary next-token targets.

The scheduled learning rate averages 0.0008874 early and 0.0000828 late, a factor of 10.72. The early intervention leaves 1,536 more updates before evaluation, compared with 1,024 for the late intervention. Adam also carries gradient history. The result concerns timing under this particular schedule. It cannot separate the model’s age from the learning rate, batch content and remaining training time.

## Measuring sensitivity

Take dot loss minus radial loss as the original gap. A positive gap favors radial. Let x and y be the changes in dot and radial losses after we reorder the batches. The gap changes by x − y. In the scatterplot that is the signed vertical distance to the diagonal, positive below it. A point on the diagonal means both losses changed equally.

The mean squared change across the 24 paired comparisons is

$$
\operatorname{mean}((x-y)^2) =
\operatorname{mean}(x^2)+\operatorname{mean}(y^2)-2\operatorname{mean}(xy).
$$

The last term tells us how much the two movements cancel or reinforce. It uses the uncentered product. The [Lean proof](proof/README.md) derives this identity, bounds on the displacement and a condition under which smaller individual movements can produce a larger gap change. The same calculation applies to log rank.

## Scope and checks

The evaluation uses [1,024 grant objectives](../grant-objectives/README.md) and [533 city meetings](../teacher-removal/README.md), with equal weights for Seattle and Long Beach. The sources are [European Commission CORDIS](https://cordis.europa.eu/data/cordis-h2020projects-csv.zip) and [MeetingBank](https://doi.org/10.5281/zenodo.7983743). We studied these texts before. Both panels use the same training fits.

The [registered comparison](PLAN.md) crosses six starts with four orders. We sampled the two axes with replacement 200,000 times, keeping paired models and interventions together. The four two-sided percentile intervals use Bonferroni adjustment at family level 95%. The rule requires all four intervals on the same side of zero, agreement for every order and at least five common starts across both measures and both panels. The test compares squared displacements at update 2,048. Earlier checkpoints and signed means are descriptive. The exhaustive enumeration checks simulation error on this grid. Only one permutation per order was tested.

I denotes unchanged training, E the early shuffle, L the late shuffle. The downloadable shifts use intervention minus unchanged training. Loss is in nats and rank uses natural logarithms. Squared contrasts in the tables use natural units before conversion. Public artifacts contain aggregates. Full replay needs the original archived training and evaluation windows.

[Scores](scores.csv) · [Individual fits](cells.csv) · [Paired changes](paired.csv) · [Summary](shifts.csv) · [Tests](tests.csv) · [Exhaustive intervals](exact.csv) · [Learning rates](rates.csv) · [Independent checks](audit.log)
