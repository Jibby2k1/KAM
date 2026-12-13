# The gates learned opposite directions

The [prefix experiment](../prefix/README.md) showed that earlier text can help a model trained to use it. We tried starting with a strong local model and letting each attention head learn how far to move toward a wider view. **Both versions learned to use the wider view and both predicted worse than local dot.** The surprise came from the control. It learned to move away from the current token and slightly improved prediction.

![Signed coefficients by training update for full and current-token alternatives](split.png)

## What changed during training?

Each decoder has two layers with three heads each. We add one scalar per head. Let x be a head's local output over up to three positions. The alternative y uses the same scores and values with either all earlier positions including the current one, or just the current token. The output is x + tanh(s)(y − x). All six scalars start at zero and train jointly with the decoder. This is a fixed coefficient for each head once trained. It cannot choose a different coefficient for each input.

At update 32 both signs were present in each arm. At update 128 **all 288 full-context coefficients were positive and all 288 current-token coefficients were negative**. This held at every later recorded checkpoint. These are 24 fits × two scoring rules × six heads per alternative. Heads in one model share training and are dependent. By update 512 both full-context variants had higher mean calibrated loss than their respective local models on development data, grants and meetings.

[Try a scalar update](https://www.raulv.dev/KAM/signed-lab.html) · [Derivation and ten Lean theorems](proof/README.md) · [Checkpoint differences](shift.csv)

## Predictions at update 2,048

Calibrated perplexity, lower is better. Each entry exponentiates the mean loss across 24 fits.

| Attention | Grants dot | Grants radial | Meetings dot | Meetings radial |
|---|---:|---:|---:|---:|
| Full baseline | 147.99 | 146.69 | 163.26 | 158.70 |
| Local baseline | 128.44 | 128.49 | 127.36 | 126.79 |
| Local with full alternative | 132.60 | 132.06 | 152.74 | 148.08 |
| Local with current-token alternative | 128.07 | 128.13 | 126.93 | 126.39 |

### Registered comparisons

Extra loss of the full-context gate in millinats per target. Positive values mean worse predictions. The downloadable tests use the opposite sign to express savings.

| Scoring rule and reference | Grants | Meetings |
|---|---:|---:|
| Dot versus local dot | 31.89 [26.16, 37.88] | 181.71 [152.57, 204.71] |
| Radial versus local dot | 27.85 [21.42, 36.43] | 150.72 [123.27, 183.18] |
| Dot versus matched current-token gate | 34.79 [28.51, 41.17] | 185.06 [156.60, 207.54] |
| Radial versus matched current-token gate | 30.22 [24.43, 36.44] | 158.36 [132.15, 189.01] |

Every comparison lost in all 24 cells for both calibrated loss and correct-token log rank on each panel. Neither candidate advances. The [registered rule](PLAN.md) used paired resampling of six starts crossed with four orders and Bonferroni adjustment over 16 intervals. The intervals describe training variation on fixed, previously studied documents.

### Why the control is interesting

Write the current-token coefficient as −a with a positive. If the local probability on the current token was w, its effective weight becomes (1+a)w − a. Every earlier local weight is multiplied by 1+a. A coefficient of −0.25 changes a current weight of 0.40 to 0.25. A sufficiently small starting weight can even become negative. The measured negative gate alone cannot establish that effective weights crossed zero.

In a post hoc comparison with the corresponding local baseline, the control saved 2.89 and 3.35 millinats for dot on grants and meetings. Radial saved 2.79 and 3.18. All 24 pairs improved for each architecture and panel. The comparison was outside the registered family. The gain could reflect earlier-token emphasis, signed weights or optimization. It warrants independent replication.

## Dependence after training

Closing all six full-context gates at evaluation increased grant loss by 81.33 and 82.21 millinats for dot and radial, and meeting loss by 121.93 and 125.62. The network adapted to the route. Removing it after training cannot reproduce local training. In the [same two prefix swaps](../prefix/README.md), keeping the last nine inputs fixed, the corresponding costs were 10.49 and 11.59 on grants and 4.72 and 5.13 on meetings. These swaps sample eight positions. Closing gates uses all 150. The current-token controls were exactly invariant to both swaps. These interventions are descriptive.

## Scope and verification

The [same inputs](../prefix/provenance.md) cover 153,600 next-token targets from 1,024 CORDIS objectives and 79,950 from 533 MeetingBank transcripts with equal city weights. Each fit used 9,830,400 training targets and development-only calibration. Both gated arms compute two dense attention maps with shared scores and six extra parameters. Plain local attention computes one map. This is a matched token budget with extra computation for the gated models.

HPG jobs 55537369–55537376 used 5,892 L4 seconds. All 48 local replays reproduced their archived arrays. All 96 new fits matched local initial scores, weights shared with the local models, data order and calibration. The original full baselines use archived scores. Independent calculation reproduced all 32 interval endpoints. Exhaustive resampling over 16,170 multiplicity patterns agreed on the signs. The formal descent result concerns a single scalar with a directional smoothness assumption. It gives no guarantee for joint AdamW updates or transfer.

[Scores](scores.csv) · [Tests](tests.csv) · [Cells](cells.csv) · [Paired effects](contrasts.csv) · [Trajectory](trajectory.csv) · [Coefficients and gradients](gradients.csv) · [Interventions](interventions.csv) · [Enumeration](exact.csv) · [Audit](audit.log)

Gradient coherence in the table is the magnitude of the summed pre-clipping gradient divided by the sum of its magnitudes since the preceding checkpoint. Alignment compares the sign of the coefficient change with the negative summed gradient. Full replay needs the private inputs and archived controls.
