# Earlier text helps a full model, yet local training wins

Two questions give different answers. **Does a model trained with wide attention benefit from the original earlier text?** Yes on average across the two full models. **Should we train with wide attention at this budget?** The locally trained models still won on these same predictions.

We held the nine most recent input tokens and the target fixed. We swapped the earlier prefix with a different document from the same source, keeping Seattle and Long Beach separate. The replacement has the same length and positions. We compared two independent donor assignments with the intact text. A positive cost means the original prefix helped.

![The cost of swapping the prefix varies strongly by position in meetings](split.png)

## Perplexity on the exact same prediction targets

| Panel | Model | Original | Swapped | Local retrain, either input |
|---|---|---:|---:|---:|
| Grants | Dot | 148.84 | 152.53 | 130.20 |
| Grants | Radial | 147.44 | 151.79 | 130.21 |
| Meetings | Dot | 169.30 | 170.52 | 133.55 |
| Meetings | Radial | 164.87 | 166.06 | 133.01 |

We exponentiate mean calibrated loss. This comparison uses eight positions per document. The [earlier context comparison](../context-cross/README.md) used all 150. Each architecture was trained with ordinary next-token loss for 2,048 updates of 4,800 targets. The local model had the same training budget with a restricted receptive field. The comparison with local models here is descriptive.

## Registered tests

| Quantity | Panel | Loss × 1,000 | Log rank × 1,000 |
|---|---|---:|---:|
| Mean cost | Grants | 26.80 [24.77, 28.48] | 22.28 [20.23, 24.31] |
| Mean cost | Meetings | 7.15 [2.15, 12.76] | 5.11 [0.91, 9.17] |
| Radial cost minus dot cost | Grants | 4.53 [1.13, 8.44] | 4.24 [0.99, 7.55] |
| Radial cost minus dot cost | Meetings | 0.01 [−5.74, 6.62] | −0.76 [−7.70, 5.63] |

The mean cost passed the [joint rule](PLAN.md) for both metrics and panels with every order and five common initializations favorable. The radial difference was unresolved across panels. The adjusted bootstrap intervals describe training variation conditional on these documents, donors and positions. We drew 200,000 paired resamples across six starts and four orders, with Bonferroni adjustment for eight tests. Independent recomputation matched the 16 endpoints. Enumeration of all 16,170 bootstrap multiplicity patterns preserved every endpoint sign.

The two donor assignments each gave positive mean costs in both cities and on grants. In a [post hoc sensitivity check](sensitivity.csv), original text helped loss at eight of eight grant positions and four of eight meeting positions. Dropping any single position left the two panel averages positive. Long Beach alone could reverse sign. The plot changes both the prediction position and the length of the swap, so its slope cannot identify the effect of distance.

## What can we infer about attention?

The swap can break topic continuity, syntax or repeated phrases. The test does not isolate retrieval of a particular fact. Nor is the swap cost a direct estimate of conditional mutual information. It depends on the fitted predictor and on how we corrupt its input.

[Explore the vector geometry](https://www.raulv.dev/KAM/mass-lab.html). The [Lean derivation](proof/README.md) separates changes in the recent mean value, earlier mean value and attention weight. At fixed weights, a head moves by the distant weight times the change in distant mean. The prefix experiment can change all three quantities together.

## Evidence and checks

We used 8,192 targets from 1,024 [CORDIS](https://cordis.europa.eu/data/cordis-h2020projects-csv.zip) grant objectives and 4,264 from 533 [MeetingBank](https://doi.org/10.5281/zenodo.7983743) transcripts. Each city has half the meeting weight. Seven of 24,912 assigned swaps left a one-token prefix unchanged and remained in the comparison. All documents had been studied previously.

Jobs 55536561–55536568 used 3,814 L4 seconds. All 96 original training, calibration and evaluation records matched at the array byte level. Identity reconstruction and all local logit comparisons were exact. Both full models responded in each cell. Only aggregates and code are public. Replay needs the original private windows and archived controls.

[Identity audit](provenance.md) · [Scores](scores.csv) · [Cells](cells.csv) · [Positions](positions.csv) · [Tests](tests.csv) · [Paired estimates](contrasts.csv) · [Enumeration](exact.csv) · [Audit](audit.log)
