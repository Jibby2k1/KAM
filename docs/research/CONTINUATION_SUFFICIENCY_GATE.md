# When does a continuation cache help enough to use it?

The previous comparison found that giving some probability to older continuations helped on central-bank speeches. It gave no clear gain on essays, even though the candidate set contained the actual token at similar rates. We tested whether an inference-visible gate can estimate when to trust those continuations on archived text.

Let (p(y)) be the base probability of the actual token, (q(y)) the cache probability and (a) the fraction of the prediction assigned to the cache. The improvement in log score is (log(1+a(q(y)/p(y)-1))). If the base already assigns a token 20% and the cache assigns it 22%, the ratio is 1.1. If the base assigns it 0.1% and the cache assigns it 5%, the ratio is 50. Both predictions are supported by the cache. The second offers much more room for improvement. Under labels actually drawn from the base predictor, the initial expected improvement is zero, and every normalized alternative has nonpositive expected log-score gain. [Checked Lean statements](GateScore.lean)

![Paired all-target comparisons, dose percentiles, and a descriptive contrast between support rates and realized gain.](../demo/continuation-sufficiency-gate.png)

## Archive comparison

We freeze the stronger backoff predictor and the same continuation candidates. A small sigmoid gate learns a dose of 0–25% from nine visible features. They measure base mass on support, candidate confidence and entropy, the divergence between the candidate and base probabilities, and the age of the retrieved history. Each seed uses 15,527 eligible examples from the original training tape. Sixty-four archived development hosts select regularization and constants. The other 64 provide the commissioning panel of 35,761 adjacent targets, of which 280 are eligible and 174 have the actual token in the candidate set. No new-source predictor outcomes are used for selection.

Positive values favor the full gate. The intervals pair the three seeds and resample commissioning hosts. All rows report **millinats per target**, including positions where the gate cannot edit the forecast.

| Control | Full gate improvement |
| --- | ---: |
| Fixed 12.5% dose | +0.253 [0.091, 0.429] |
| Tuned constant dose | +0.088 [−0.044, 0.196] |
| Constant matched to mean calibration dose | +0.124 [0.009, 0.216] |
| Gate using base mass on support alone | +0.031 [−0.061, 0.115] |
| Permuted doses within equal candidate counts | +0.155 [0.030, 0.272] |
| Uniform candidate weights with the full dose | +0.073 [0.017, 0.133] |
| Reversed candidate weights with the full dose | +0.168 [0.061, 0.286] |

The tuning fold selected the upper dose limit of 25% for the constant control in all three seeds. The full rule improves over permuting its doses at the same candidate count and over using its mean calibration dose everywhere. Its advantage over the tuned constant and the one-feature gate remains uncertain. The registered rule required at least +0.15 millinats per target, a positive interval and a positive gain each seed against all four main dose controls. It missed the rule. No fresh source evaluation was opened.

## Candidate support and usefulness separate

In the lowest-dose quarter, the observed token appeared among candidates about **82%** of the time and the gate lost about **11 millinats per eligible target** on average versus no continuation. In the highest-dose quarter, support was only **57%**, yet the gain averaged about **170 millinats per eligible target**. These are descriptive bands defined by the learned dose. They reflect how useful the continuation distribution was relative to this frozen base in those bands. They are not a causal effect of changing support or the dose quantile.

The fixed-dose weight interventions show that the observed allocation among candidates also matters on this archive. They do not establish the same effect on the independent speeches and essays. HiPerGator arrays 55226106 and 55226131 completed three GPU captures and three CPU fits outside Bala. [Per-seed results and dose summaries](CONTINUATION_SUFFICIENCY_GATE_RESULTS.json) · [Independent count comparison](COUNT_CONTINUATION_TRANSFER.md)
