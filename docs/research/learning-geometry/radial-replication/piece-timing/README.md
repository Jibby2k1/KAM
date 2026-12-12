# A one-token delay removes much of the gain

**The position of the decision matters.** Both decoders learned better next-token probabilities when the local two-piece rule fired immediately. Applying the decision one token later preserved almost exactly how often the decoder combined pieces, but cost 0.243–0.279 nats per token on the four opened panels. All nine paired starts favored the current trigger in every comparison with the delay. Three randomized controls also lost on every panel.

![Savings from current timing over delayed timing by source and trigger transition](timing.png)

The largest difference came just as the detector switched on. These positions accounted for 22.8% of targets and 69.8% of total savings for dot and 68.4% for radial. On PubMed, dot perplexity was 44.05 with the current rule and 58.19 with the delay. Accuracy was 28.13% and 23.58%, respectively.

This localizes the prediction difference. It cannot establish whether the immediate input, training adaptation or effects propagated from earlier positions caused it. Both arms learned from scratch under their own rule. Nor does it establish semantic word understanding or an advantage specific to radial attention.

## Why a one-token delay?

Imagine the rule turns on for the middle of a word. In both arms a positive decision mixes the **current** and **previous** embedding at the position where the decision is applied. We delay the decision only. The delayed arm never looks ahead.

    Current      0 0 1 1 0 1
    Delayed      0 0 0 1 1 0
    Difference   0 0 1 0 −1 1

Every decision except the final one reappears one step later. Summing the difference leaves only the last decision. This is also the number of onsets minus offsets. The rules therefore differ by at most one mix in 150 positions per prefix. [Lean proof](Timing.lean) and [axiom audit](proof.log) verify the identities. In the observed panels the difference was 0.27–0.31 percentage points. The proof concerns the trigger counts, not model quality.

## Design

The [plan](PLAN.md) uses nine paired starts for each of dot and radial, with one epoch over 4,915,200 next-token targets. All panels had been examined in earlier experiments. We use the [two-piece setup](../local/README.md) with the same tokenizer, model size, order, normalization and schedule. The current trigger is the earlier Gated 2 rule. News and PubMed each contain 614,400 targets and XSum and arXiv each contain 307,200.

The three randomized controls use a single field of uniform draws independent of the text. The global trigger uses a single training rate. The token trigger uses the rate for the current token. The token-position trigger also conditions on absolute position with smoothing. None uses the evaluation labels. See [mask definitions](INTAKE.md) and [observed frequencies](qualification.log). The global trigger on XSum and both token-based controls on arXiv missed the original rate by more than two percentage points. Interpret these rows as frequency-shifted. A single random field leaves uncertainty over other fields unmeasured.

## Loss saved by the current rule

Positive values favor the current rule over the listed control. Intervals in nats per token use 40,000 paired draws of starts and 64 contiguous article blocks, with a two-sided 95% familywise Bonferroni adjustment across 32 contrasts. Consistency requires eight or more favorable starts and a positive lower bound for each panel and each decoder. [Start counts](results.log)

| Decoder | Candidate over reference | News | PubMed | XSum | arXiv |
|---|---|---:|---:|---:|---:|
| Dot | Current over Delayed | +0.2739 [+0.2528, +0.2893] | +0.2785 [+0.2738, +0.2833] | +0.2448 [+0.2213, +0.2612] | +0.2486 [+0.2273, +0.2739] |
| Dot | Current over Global | +0.3244 [+0.3003, +0.3455] | +0.3669 [+0.3616, +0.3724] | +0.2945 [+0.2712, +0.3135] | +0.2601 [+0.2321, +0.2852] |
| Dot | Current over Token | +0.1674 [+0.1526, +0.1805] | +0.1898 [+0.1853, +0.1939] | +0.1581 [+0.1507, +0.1670] | +0.1322 [+0.1092, +0.1528] |
| Dot | Current over Token-position | +0.1670 [+0.1555, +0.1794] | +0.1899 [+0.1856, +0.1941] | +0.1571 [+0.1461, +0.1672] | +0.1319 [+0.1106, +0.1543] |
| Radial | Current over Delayed | +0.2792 [+0.2626, +0.2929] | +0.2783 [+0.2731, +0.2833] | +0.2521 [+0.2345, +0.2699] | +0.2434 [+0.2221, +0.2710] |
| Radial | Current over Global | +0.3471 [+0.3360, +0.3586] | +0.3681 [+0.3625, +0.3735] | +0.3139 [+0.2966, +0.3294] | +0.2597 [+0.2314, +0.2828] |
| Radial | Current over Token | +0.1872 [+0.1785, +0.1976] | +0.1913 [+0.1865, +0.1957] | +0.1709 [+0.1585, +0.1806] | +0.1292 [+0.1041, +0.1504] |
| Radial | Current over Token-position | +0.1839 [+0.1750, +0.1915] | +0.1908 [+0.1866, +0.1949] | +0.1662 [+0.1526, +0.1790] | +0.1307 [+0.1053, +0.1545] |

## Next-token scores

Each cell gives average loss in nats, perplexity and top-one accuracy.

| Decoder | Input | News | PubMed | XSum | arXiv |
|---|---|---:|---:|---:|---:|
| Dot | Current | 4.7419 / 114.66 / 15.96% | 3.7853 / 44.05 / 28.13% | 5.1096 / 165.60 / 14.65% | 5.0722 / 159.53 / 16.30% |
| Dot | Global | 5.0663 / 158.59 / 11.52% | 4.1522 / 63.58 / 22.37% | 5.4041 / 222.32 / 10.89% | 5.3323 / 206.92 / 12.98% |
| Dot | Token | 4.9094 / 135.55 / 13.68% | 3.9750 / 53.25 / 25.27% | 5.2677 / 193.97 / 12.62% | 5.2044 / 182.07 / 14.78% |
| Dot | Delayed | 5.0159 / 150.79 / 11.95% | 4.0638 / 58.19 / 23.58% | 5.3544 / 211.54 / 11.08% | 5.3208 / 204.55 / 12.71% |
| Dot | Token-position | 4.9090 / 135.50 / 13.66% | 3.9752 / 53.26 / 25.26% | 5.2667 / 193.77 / 12.62% | 5.2041 / 182.01 / 14.78% |
| Radial | Current | 4.7094 / 110.98 / 16.39% | 3.7774 / 43.70 / 28.26% | 5.0841 / 161.44 / 14.93% | 5.0695 / 159.10 / 16.32% |
| Radial | Global | 5.0565 / 157.04 / 11.76% | 4.1455 / 63.15 / 22.48% | 5.3980 / 220.96 / 11.02% | 5.3292 / 206.28 / 12.98% |
| Radial | Token | 4.8966 / 133.83 / 13.89% | 3.9686 / 52.91 / 25.37% | 5.2551 / 191.54 / 12.78% | 5.1988 / 181.05 / 14.84% |
| Radial | Delayed | 4.9886 / 146.73 / 12.40% | 4.0557 / 57.72 / 23.75% | 5.3362 / 207.72 / 11.38% | 5.3129 / 202.94 / 12.77% |
| Radial | Token-position | 4.8933 / 133.40 / 13.91% | 3.9682 / 52.89 / 25.36% | 5.2503 / 190.62 / 12.80% | 5.2003 / 181.32 / 14.84% |

## When the trigger switches

Descriptive loss saved by the current trigger over the delayed trigger, weighted by target count across sources. Both models trained under their own rule. Loss differences can persist where the rules agree.

| Event | Targets | Dot nats per token | Radial nats per token | Dot total nats | Radial total nats |
|---|---:|---:|---:|---:|---:|
| Both off | 626,741 | +0.0944 | +0.1005 | +59179 | +62993 |
| Turns off | 414,522 | +0.1744 | +0.1817 | +72310 | +75330 |
| Turns on | 419,918 | +0.8165 | +0.8054 | +342848 | +338213 |
| Both on | 382,019 | +0.0436 | +0.0477 | +16671 | +18220 |

## Audit

The first submission stopped in evaluation when the loss tensor was reshaped using all five masks. Four pending tasks were canceled. The corrected submission used the selected mask for reshaping. [CPU tests](fixture.log) check both architectures and partial batches. No outcome comparisons from the failed jobs entered the analysis.

[Replay checks](audit.log) require exact training losses, gradient norms, checkpoint hashes and predictions against the earlier selective two-piece model. To replay the aggregate analysis with NumPy and Matplotlib, run `python analyze.py`, `python audit_bounds.py`, `python groups.py` and `python plot.py`. Block sums are ordered by decoder, start, mask, source, transition, block and metric. Training, generation of masks and extraction require private source tensors, tokenizer and original receipts.
