# The model learned more from changing how it used the bends

We took the same small language model at update 128 and trained copies to update 512. Some copies could move the bends. Others could only change how strongly each bend affected the query and in what direction. The rest of the decoder kept learning in every copy.

**On Reuters and BillSum, freezing the two output columns of each bend pair cost far more than freezing its input directions and offsets.** The smaller effect was measurable too. Neither finding cleared the tests on Europe PMC or Kubernetes. This limits the claim to the training regime and text samples examined here.

![Loss changes when parts of the model stop learning, compared with three alternatives trained from initialization](plasticity.png)

## What happened when we stopped learning a part?

Each plane computes q + W (|Vq + b| − μ). An input line is a row of V together with its offset b. Each column of W maps one feature back to the query. The output here is local to the query, distinct from the model's vocabulary prediction layer.

| Change after 128 | Reuters cost | BillSum cost | Familiar tests passing |
|---|---:|---:|---:|
| Fix input lines V and b | 0.037–0.046 | 0.037–0.043 | 8/8 |
| Fix output W | 0.375–0.458 | 0.280–0.523 | 8/8 |
| Fix both | 0.401–0.483 | 0.305–0.550 | 8/8 |
| Allow positive input scaling but fix line locations and angles | 0.017–0.022 | 0.012–0.017 | 7/8 |

Costs are millinats per predicted token relative to continuing full training. Ranges span the four variants, not uncertainty intervals. The last row matters because multiplying a row and its offset by a positive constant preserves the bend location but changes the response. The stricter requirement that both line controls hurt in every variant failed on centered diagonal BillSum. With W fixed the analogous comparison passed in seven of eight familiar cases too.

In the centered variant, scaling the signed input by r instead of scaling the output column changes the response by (r−1) w μ. We also scaled the center by r. This companion condition cost 0.024–0.030 millinats relative to full training on the familiar samples. It performed worse than leaving the center alone in each of the four paired comparisons. [Scaling and projection identities](Ray.lean) · [Axiom audit](Ray.log)

## A worked example

On BillSum with diagonal uncentered bends, fixing both parts cost 0.550 millinats. To split that loss, release the input lines first, then release the output columns. Repeat in the reverse order. Credit each part with its mean saving across orders.

    Input credit  = ((both fixed − only W fixed) + (only lines fixed − free)) / 2
    Output credit = ((both fixed − only lines fixed) + (only W fixed − free)) / 2

The input received 0.033 and the output 0.517. Subtracting the credits cancels the fully free and fully fixed losses. The difference was 0.484 [0.331, 0.646]. This exploratory direct comparison favored the output on all eight familiar cells. It measures which parameters were useful to keep training after the split. It cannot say where all the information is stored.

## How much came from a fixed set of bends?

We trained a separate model with the input lines fixed from initialization and W starting at zero. The query projection itself could still change. On the four uncentered familiar comparisons this model retained **94.1–95.2%** of the measured log-loss advantage over dot. For example, diagonal BillSum saved 1.590 millinats with fixed lines versus 1.670 with learned lines. The ratio is about 95.2%. The larger saving translates to about 0.17% lower perplexity.

After seeing the results we asked whether the fixed gain exceeded 80% of the full gain. We tested the paired linear contrast rather than dividing noisy draws. It passed on all four uncentered familiar comparisons and none of the centered ones. This threshold and the credit breakdown are exploratory.

**Fixed lines do not fix the effective features of the network.** The upstream query projection can rotate and the keys can compensate. The [coordinate proof and numerical checks](../bend-coordinates/) explain how a direction can change without affecting a single attention score, and when imposing the offsets as well becomes harder.

## Ordinary prediction

Perplexity for one consistent reference configuration, random perpendicular uncentered, based on mean loss over 16 starts. Lower is better. All other variants and accuracy, confidence, signed confidence gap and Brier scores are in the [full table](metrics.csv).

| Sample | Dot | Matched affine | Fixed from start | Fully learned |
|---|---:|---:|---:|---:|
| Reuters | 38.696 | 38.674 | 38.650 | 38.647 |
| BillSum | 17.144 | 17.137 | 17.117 | 17.116 |
| Europe PMC | 255.297 | 255.361 | 255.207 | 255.203 |
| Kubernetes | 410.729 | 410.887 | 410.884 | 410.894 |

Fully learned beat dot in seven of eight familiar comparisons. Against a parameter-matched affine head, it cleared only two, both on uncentered BillSum. No registered comparison cleared on either external sample. We did not meet the criterion to promote a new architecture. The reference model's mean top prediction confidence exceeded its accuracy by 6.88 points on Europe PMC and 7.27 points on Kubernetes. Dot had similar gaps of 6.85 and 7.26 points. Better familiar log loss did not establish better calibration.

## Design and checks

The two-block decoder uses 96 hidden coordinates, three heads per block, 16 two-coordinate planes per head and 2,046 vocabulary outputs. Dot stores 635,742 parameters. The other heads store 636,702 including the extra 960 coefficients. The curves have 576 incoming coefficients and 384 outgoing weights. A fixed dictionary leaves only the 384 output weights movable in the branch. A ray update permits 192 incoming scales. These are parameter counts, not matched FLOPs. The affine comparison has the same stored count and replaces absolute value by the identity.

Each complete training path used 512 batches of 32 windows with 150 targets each, or 2,457,600 target exposures including repetitions. At 128 we cloned weights and AdamW state. Constraints restore the chosen coordinates after each update, so weight decay and momentum cannot silently change them. We clip full gradients before the constraint. The ray control projects the proposed augmented row back to the positive ray of its snapshot. Its effect includes the optimization rule. Earlier loss trajectories, snapshots, final parameter digests, held losses and accuracies reproduced exactly for the free arms. The unmasked first update after cloning matched across branches.

We used 16 paired starts in each of four variants. Original and centered training use either random perpendicular directions or diagonal sum and difference directions. Dot is shared across the four variants within each start. Reuters and BillSum each use 512 windows, Europe PMC 256 windows from six journals and Kubernetes 100 windows in 82 groups. All samples had been examined previously. With 100,000 paired bootstrap draws over starts and groups, decisions require a 95% Bonferroni interval excluding zero and at least 13 agreeing starts. We adjusted 208 registered tests and 64 exploratory tests as separate families. Shared articles and the small number of journals limit generalization.

All 25 HPG L4 allocations finished, 18 Joel Harley and seven SPS, totaling 2,087 GPU-seconds. All 32 bundles and both independent analyses passed. [Registered contrasts](gates.csv) · [Exploratory contrasts](secondary.csv) · [Chart](chart.py). CSV loss units are nats. A contrast A-B reports loss of A minus loss of B. O and P denote random perpendicular and diagonal, N and C original and centered. Lines and readout name the part held fixed. Dictionary fixes lines from initialization. Prefix records the shared update-128 model.
