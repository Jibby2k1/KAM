# Do stable memory-preference labels improve a learned reader?

Shared rounding previously made exact-swap preference labels agree
with the fully wide reference on about 97.5% of pairs. We test
whether that numerical correction improves an inference-visible
compact reader. All queries, candidate pairs, checkpoint weights,
and training budgets stay fixed across label conditions. The inputs
contain the two records' visible statistics, short-context confidence,
and a rank-16 projection of their local residual difference. The
feature uses both local attention contractions and a short-context reference. The
inference path receives neither the observed target nor either
counterfactual downstream suffix.
[Earlier numerical correction](KV_PRECISION_LOCALIZATION.md)

The main arms share the same predictive projection. It is fitted
only on training hosts from conditional cross-moments between
signed local displacement and wide-reference preference. The 16
conditions cross short-context entropy and pair-attention magnitude
quartiles for that layer. A separate width-matched check replaces
this basis with energy principal components or a random projection
at the same retained norm. These controls distinguish the label
comparison from the representation comparison. Shuffled labels and
the longer-context expectation are secondary controls.

Candidate exchange flips both the signed local displacement and its
signed preference, leaving their product invariant. Lean verifies
that fact and the exact one-dimensional square-loss decomposition
that motivates a predictive cross-moment. The proof concerns a fixed
scalar direction. It gives no guarantee for the trained nonlinear
reader on a new source.
[Lean proof](PreferenceMoment.lean) · [Axiom audit](PreferenceMoment.audit)

## Better training fit, unresolved transfer

We trained 21 readers, each with 2,625 parameters, across three
paired seeds. The preference scorer shares weights across
both candidate orders and subtracts their scores. Each arm uses
768 optimization steps and the same calibration-only selection
of its attention prior. Scoring the original next token measures
the loss of the chosen record over the frozen two-record comparison.

| FP32 preference agreement | Independent labels | Shared labels | FP32 labels |
| --- | ---: | ---: | ---: |
| Training hosts, all pairs | 50.97% | 55.62% | 55.62% |
| Training hosts, largest FP32 margin decile | 61.81% | 75.92% | 75.94% |
| Calibration hosts, all pairs | 48.89% | 48.66% | 48.68% |
| Held web hosts, largest FP32 margin decile | 50.72% | 50.69% | 50.59% |
| New Zealand reports, largest FP32 margin decile | 53.20% | 53.20% | 53.10% |

Training and calibration agreement are measured on the raw score.
Held agreement includes the frozen attention prior. The shared-label
reader fits strong training preferences more closely. The geometry
basis also uses those training examples, making it important to
evaluate future claims on groups excluded from both basis fitting
and scorer training. [In-training and calibration audit](kv-stable-label-fit.json)

## Held choice utility

Each gain is in millionths of a nat per next token. Positive values
indicate lower ordinary loss. We resample whole web hosts or report
families and use simultaneous intervals for the two primary
contrasts. The web and New Zealand panels reproduce every stored
exact pair utility. Both are historical teacher panels and were
excluded from student training and calibration.

| Panel | Shared labels vs pair attention | Shared vs independent-rounding labels |
| --- | ---: | ---: |
| Web, 23,040 targets and 171 hosts | +7.77 [−10.75, +26.71] | −2.54 [−21.62, +15.81] |
| New Zealand, 8,192 targets and 16 reports | +7.79 [−27.17, +38.20] | +8.40 [−20.58, +35.76] |
| USDA, 8,192 targets and 16 reports | +30.70 [+3.71, +59.20] | +23.28 [−0.25, +50.03] |

The fresh panel comes from 16 USDA Economic Research Service reports
published in 2026. It includes 12 reports dated January–September
and four dated October–December, with four nonoverlapping 1,024-token
windows per report. The exact 32-token-span screen found zero overlaps
across 182,886,768 offsets in 46 earlier archives. The first extraction
selected some short report summaries. We corrected the filenames to
use the official full reports before tokenization or scoring. The
scorer and its calibration settings were already fixed.
[Official publication catalog](https://www.ers.usda.gov/publications)
· [Publisher website policy](https://www.ers.usda.gov/about-ers/policies-and-standards/website)

On these new reports, the label correction itself agrees with the FP32
reference on **96.69%** of pairs, compared with **53.80%** for independent
rounding. Agreement is **100%** versus **68.11%** among the largest tenth
of FP32 margins. These numbers measure the reliability of the
counterfactual label arithmetic. The student must predict the
choice from a smaller set of visible features.

![Agreement with FP32 during calibration and ordinary next-token gain from the shared-label reader on three frozen panels](../demo/kv-stable-label-learning.png)

On fresh USDA reports, the shared-label reader improves on pair
attention in all three seeds. Mean selected-pair NLL falls from
**1.872162 to 1.872131**. All three gains over the independently
rounded reader are also positive, with a paired interval that
includes zero. The shared-label policy misses the two-contrast
advance criterion. Its agreement on the largest FP32 margin
decile is **49.72%** on these reports. Thus the new source
replicates numerical label fidelity, while evidence for improved
reader utility over the matched label control remains unresolved.
Secondary geometry and teacher controls are archived with the
full learning traces.

The HPG training-label replay **55165870**, basis **55165904**,
and fits **55165966** finished outside Bala. The archived tests
completed as **55166502** and **55166503**. The new publisher's
tape qualified as **55167597**, followed by input and precision
replays **55167598** and **55167599**, and scoring **55167600**.
[Web aggregate](kv-stable-label-web.json) · [New Zealand aggregate](kv-stable-label-nz.json)
· [Fresh USDA aggregate](kv-stable-label-ers.json) · [USDA label check](kv-stable-label-ers-fidelity.json)
