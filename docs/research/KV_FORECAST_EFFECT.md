# Which part of a memory choice can the compact reader learn?

A candidate memory changes scores for many possible next tokens.
The reader chooses between records by weighting each token's
predicted score change by its forecast probability. This experiment
measures the two components separately on the frozen memory swaps
and branch outputs. [Earlier stable-label learning comparison](KV_STABLE_LABEL_LEARNING.md)

For every position, the 256-token forecast chooses a fixed 32-token
support before the observed token is known. Three frozen causal
forecasts reweight that support. They see 256 tokens, 320 tokens, or
the full 639 or 1,023 tokens. We also compute whole-vocabulary
expectations, which reveal the role of omitted terms. The 320-token
arm explicitly reads 64 additional raw tokens. Every arm scores
the observed next token only after making its choice.

The learned effect and direct scalar heads use the same 2,721
parameters, local features, and calls across token slots. The first
reconstructs the vector of exact token score differences and the
second fits the full long teacher's scalar score. A separate small
head learns to reweight the short support toward the long forecast;
a shuffled full-forecast target is its control. Fitting uses three
paired seeds and the same 384 updates. No observed-token labels
select an attention mixture at calibration. The supervision uses
the exact stored output scores from the original BF16 endpoints;
it does not apply the later coupled-precision correction.

For effect `d` and forecast `p`, the preference is their weighted
sum. Lean proves that the prediction error can be split into a
forecast error on the true effects and an effect error weighted by
the predicted forecast. It also bounds the forecast contribution
by the forecast's total absolute error times the largest token
effect. This certifies when forecast perturbations are too small
to reverse a preference on the fixed support.
[Lean proof](ForecastEffect.lean) · [Axiom audit](ForecastEffect.audit)

## The wider forecast helps when the effect is known

![Exact and learned record-choice gains across three text sources, and calibration learning curves for the compact forecast](../demo/kv-forecast-effect.png)

| Contrast with exact effects | Web hosts | New Zealand reports | USDA reports |
| --- | ---: | ---: | ---: |
| Long vs short forecast, identical top-32 support | +0.467 [0.272, 0.710] | +0.787 [0.545, 1.019] | +1.003 [0.696, 1.331] |
| Full vocabulary vs top-32 support, same long forecast | +0.144 [0.025, 0.272] | +0.249 [0.140, 0.366] | +0.317 [0.157, 0.488] |
| 320 vs 256 tokens, identical top-32 support | +0.170 [−0.014, 0.438] | +0.310 [0.099, 0.557] | +0.270 [0.121, 0.440] |

Values are thousandths of a nat per next token. Paired intervals
resample whole web hosts or reports. The first two contrasts are
the simultaneous primary diagnostics. The 320-token comparison is
secondary. The short forecast's 32-token list covers **90.2–91.9%**
of observed targets. Both changing probabilities within that list
and restoring the omitted contribution have measurable effects
on all three panels.

The per-token effect estimates have Pearson correlation between
**−0.006 and +0.006** with the actual score changes, across all
three seeds and sources. Giving these estimates the long forecast
in place of the short forecast leaves choice gains unresolved.
The compact forecast's held KL to the long distribution on the
fixed support moves by less than **0.001** from the short reference
on all three panels. With exact memory effects, its reweighting
shows no clear improvement over the short forecast. Shuffling
the forecast targets strongly degrades calibration KL.

The joint learned policy misses the paired advance criterion on
all three panels. On USDA it trails pair attention by **0.000199
[0.000080, 0.000316] nats/token**. The exact effects distinguish
32-token weights and the full-vocabulary contribution, while the
learned heads leave both the forecast and effect-estimation
limitations open. More context can help a reliable effect readout.
The same forecast cannot turn an uninformative effect estimate into
a reliable choice.

At the point estimates, the extra 64 observed tokens recover **36%**,
**39%**, and **27%** of the long forecast's fixed-support gain on the
web, New Zealand, and USDA panels. This budget reference uses exact
effects from both branches. The direct reader comparison is also
unresolved when both learned heads use short-context weights, or
when both get the same additional learned forecast head. Those
comparisons match model sizes and readout work.
[Matched budget comparisons](kv-forecast-effect-matched.json)

The web and two publisher panels use previously established tapes,
with **23,040**, **8,192**, and **8,192** targets. All **78,848** paired
utilities and the original full-forecast margins reproduce exactly.
HPG capture **55169081**, fit **55169144**, held replay **55169215**,
aggregate evaluation **55169216**, and budget sensitivity
**55169723** ran outside Bala.
[Web aggregate](kv-forecast-effect-web.json) · [New Zealand aggregate](kv-forecast-effect-nz.json)
· [USDA aggregate](kv-forecast-effect-ers.json)
