# What happens when every earlier token is available?

The improvement from signed training did not reliably carry over to full causal attention. On the same 1,024 PNNL descriptions, the estimated savings over clamped training fell from 4.79–6.95 to 0.48–2.77 millinats per target. All four full-prefix loss intervals included zero. Neither scorer cleared the joint loss and rank criteria at either width. The smaller point estimates suggest a role for attention range, but the joint test for a change in benefit remained unresolved.

| Width | Scorer | Plain PPL | Clamped PPL | Signed training, clamped test PPL | Saving vs clamped [adjusted interval] |
|---|---|---:|---:|---:|---:|
| 192 | Dot | 145.359 | 145.477 | 145.407 | 0.48 [−4.23, 3.08] |
| 192 | Radial | 144.571 | 144.575 | 144.384 | 1.32 [−2.84, 4.51] |
| 384 | Dot | 111.335 | 111.238 | 111.028 | 1.89 [−8.47, 14.03] |
| 384 | Radial | 109.503 | 109.547 | 109.244 | 2.77 [−7.05, 12.49] |

Perplexity exponentiates mean calibrated loss. Savings are millinats per target. At width 192 the loss advantage shrank by 6.12 millinats for dot and 3.47 for radial. Both adjusted loss intervals for the change excluded zero, but both rank intervals included zero. At width 384 even the loss intervals for the change included zero. The 24 new jobs used 15,356 L4 seconds.

![Adjusted loss intervals](prefix.png)

There is a second, descriptive observation. With signed training and clamped evaluation at width 384, extending the window raised perplexity from 97.55 to 111.03 for dot and from 97.45 to 109.24 for radial. Having more context available did not ensure these small decoders could use it effectively at this training budget.

## Counting negative weights misses their size

![Frequency and size of the intervention](magnitude.png)

In the wider models, layer one's ordinary current-token weight averaged 0.512 with three positions and 0.042 with a full prefix. A smaller push therefore sufficed to cross zero. Layer two also crossed zero more often, even as the average change in head output fell from 0.701 to 0.226. These are descriptive comparisons across separately trained models. They do not identify a mechanism for the loss difference.

The head output here is measured before projection. Its change is the norm of the difference between two ways to mix the same value vectors. The [earlier layer intervention](../layer-interventions/README.md) instead measures the effect of training with different rules. A separate [exploratory analysis](feedback/README.md) finds small changes in first-layer relationships after changing the second-layer training rule. It uses only eight development windows.

To understand why an edit can raise the right token's score while lowering its probability, try the [interactive worked example](https://www.raulv.dev/KAM/token-gain.html). The [next-token identity](../layer-interventions/proof/TOKEN.md) compares the centered target change with forward KL. The edits table reconstructs the centered term from that identity. It is not an independent measurement of the term.

## Which freedom are we testing?

Let x be the attention-weighted average over the available positions and v the current position's value. We learn a scalar c for each head and return x + c(v − x). A negative c moves away from the current value. If ordinary attention gives the current token weight w, its new effective weight is w + c(1 − w). For example, if c = −0.1 and w = 0.05, the effective weight is −0.045. With the same c and w = 0.30 it remains positive at 0.23. That dependence on ordinary attention makes the allowed window relevant.

The clamp substitutes the normalized average of earlier values whenever the effective weight would become negative. We compare three training recipes at each width and scoring rule. Plain attention uses no extra gates. CC-C clamps the six gates throughout. SS-C permits signed weights during training, then clamps at evaluation. SS-S and CC-S in the [score table](scores.csv) are descriptive evaluations that allow negative weights at inference. All temperatures use a separate development set. The primary comparison keeps the inference rule fixed between SS-C and CC-C.

The original [width study](../width-transfer/README.md) gave each head three positions. This follow-up allows every visible position up to and including the current one. Both still use 151-token windows with 150 targets. We changed the mask at training and evaluation together. The comparison cannot separate those two changes or establish behavior beyond the window. The earlier [residual experiment](../signed-gate/README.md) mixed two different attention windows. Here the same window supplies the entire attention average within each model.

## Design and uncertainty

We paired 288 new fits to 288 archived fits on the [same 1,024 technical report descriptions](../width-transfer/SOURCE.md). This is a diagnostic on opened data. The models share input construction, token count, two layers, three heads per layer, learning rate schedule, optimizer, initial parameter values within size and scorer, and batch order. The two gated models contain 1,712,004 or 5,191,428 parameters. Plain attention has six fewer. Each fit processes 9,830,400 targets in two passes. Score update 2,048 only. The experiment matches token count and does not match computation across masks.

The [protocol](PLAN.md) requires joint improvement in development-calibrated next-token loss and correct-token log rank. Report positive savings when signed training wins. With six starts, four orders and 1,024 documents, we resample the three axes jointly across conditions for 50,000 paired draws. Two-sided percentile limits adjust for 24 tests using Bonferroni. Each decision also requires the preregistered magnitude and sign consistency across starts and orders. An unresolved comparison cannot establish equivalence. A treatment by mask interaction measures the difference between the two training gains. It does not measure which window gives lower absolute loss.

[Absolute scores](scores.csv) · [Intervals](tests.csv) · [Decisions](decision.log) · [Paired cells](contrasts.csv) · [Geometry](geometry.csv) · [Frozen inference edits](edits.csv) · [Independent checks](audit.log)

Scores and analysis code are aggregate releases. Full replay requires private windows and run archives.
