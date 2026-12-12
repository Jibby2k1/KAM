# How long does a disrupted gradient affect predictions?

[Controlled timing comparison](../clock/README.md)

**After 128 steps of sign swaps and 896 steps of normal training, models still predicted worse than the uninterrupted controls.** The average remaining cost was 4.06 millinats per news token and 6.28 per PubMed token. Disrupting the final 128 updates instead cost 0.04 and 0.07.

![Training losses after windows of sign reassignment](timing.png)

This is an exploratory follow-up on the [same opened panels](../factor/README.md). Nine paired starts per source shared one article order. Each fit used 4,915,200 training targets. Each held panel had 307,200 targets. We changed only the sign of the first layer's radial cost gradient, taking signs from other articles at the same position. Optimizer state continued through every switch.

## Timing and recovery

| Updates with swaps | News perplexity | PubMed perplexity | News excess loss at switch-off → final | PubMed excess loss at switch-off → final |
|---|---:|---:|---:|---:|
| None | 85.85 | 50.92 | 0 | 0 |
| 1–128 | 86.20 | 51.24 | 7.57 → 4.06 | 7.44 → 6.28 |
| 385–512 | 85.90 | 50.96 | 0.76 → 0.63 | 0.88 → 0.80 |
| 897–1,024 | 85.85 | 50.92 | 0.04 | 0.07 |
| 129–1,024 | 86.59 | 51.76 | 8.60 | 16.34 |
| 1–1,024 | 86.86 | 51.95 | 11.71 | 19.95 |

Losses are relative to uninterrupted training at the same checkpoint in millinats per target. The final three interventions continued to the endpoint. Later training still matters. Leaving the first 128 steps clean and disrupting all remaining steps produced more damage on average than disrupting the first 128 alone.

**The schedule limits the interpretation.** The mean learning rates in the three short windows were 0.001714, 0.000300 and 0.0000289. The early window had 59.36 times the cumulative scheduled learning rate of the late window. Equal numbers of updates do not imply equal weight displacement. The articles, recovery time and optimizer history also differ. The persistence finding is specific to this schedule. It cannot establish an intrinsic sensitive period or irreversible damage.

## Checks on the timing contrasts

Values give mean final loss difference, lower limits over articles and starts, and positive paired starts. The directional checks required at least one millinat per target, two positive adjusted lower limits and eight positive starts on each source.

| Contrast | News | PubMed |
|---|---|---|
| Early − none | 4.06 (3.67, 0.76) · 8/9 | 6.28 (5.38, 3.62) · 9/9 |
| Middle − none | 0.63 (0.57, 0.59) · 9/9 | 0.80 (0.76, 0.71) · 9/9 |
| Late − none | 0.04 (0.03, 0.02) · 8/9 | 0.07 (0.05, 0.05) · 9/9 |
| After 128 − none | 8.60 (7.89, 7.50) · 9/9 | 16.34 (15.79, 14.33) · 9/9 |
| All − after 128 | 3.11 (2.73, −0.23) · 8/9 | 3.61 (2.71, −0.25) · 8/9 |
| All − early | 7.65 (7.04, 6.36) · 9/9 | 13.67 (13.12, 12.43) · 9/9 |
| Early − late | 4.02 (3.63, 0.73) · 8/9 | 6.21 (5.31, 3.55) · 9/9 |

Middle and late missed the minimum effect. The added cost of early swaps given continued disruption missed the lower limit over starts. The other four contrasts passed. All minus early minus after 128 plus none was −0.95 on news and −2.67 on PubMed, indicating some overlap in average damage. Conditional lower limits use 20,000 paired bootstrap draws of either 32 contiguous article blocks or nine starts, with .05/28 lower tails.

All 216 repeated checkpoint hashes matched the earlier full and continuous controls. Training losses and gradient norms matched up to each switch. The 18 single-L4 tasks used 1,429 allocated GPU seconds for 108 fits including the 36 repeats.

[Protocol](PLAN.md) · [Training](scale.py) · [Decoder](decoder.py) · [Switch checks](fixture.py) · [Schedule](schedule.py) · [Data](timing.npz) · [Statistics](analyze.py) · [Plot](chart.py)

Run `python analyze.py` and `python schedule.py` with NumPy and `python chart.py` with Matplotlib. The loss array x indexes source, start, arm (none, all, early, middle, late, after 128), checkpoint (128, 256, 512, 768, 896, 1,024) and 64-article block. Training requires the previously screened inputs and CUDA.
