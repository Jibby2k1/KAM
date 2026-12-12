# Correct continuations help, and a simple copy rule is competitive

Across three frozen decoders, matching the current suffix to earlier text improved next-token prediction on all three opened panels. Changing only which continuation each key returned erased that benefit. The registered content test passed. The registered superiority test failed. One-token copy matched the longer rule within Web uncertainty and beat it on both publishers. That control also received the longer rule’s confidence bin.

![Paired gains over readout training](effect.png)

## How large was the effect?

Positive numbers favor the aligned lookup. Values are millinats per target with paired 95% host or date bootstrap intervals. Each comparison uses the final fit on 109,449 targets from 128 Web hosts and calibration on 57,173 targets from 64 separate hosts.

| Comparator | Web | APNIC | DataCite |
|---|---:|---:|---:|
| No memory | 172.8 [145.9, 201.1] | 222.2 [192.6, 254.0] | 380.4 [321.9, 447.4] |
| Width shuffle | 212.5 [187.0, 239.1] | 266.7 [237.5, 298.1] | 410.6 [360.4, 464.8] |
| Half rotation | 243.3 [216.0, 271.7] | 290.0 [259.6, 322.8] | 443.1 [388.7, 504.6] |
| Positional dot | 63.1 [55.7, 70.7] | 97.0 [88.1, 105.7] | 105.6 [94.5, 116.3] |
| Dot at identical mass | 70.8 [62.4, 79.4] | 103.0 [92.9, 113.2] | 117.3 [106.1, 128.3] |
| Frequency | 158.1 [134.9, 182.0] | 207.8 [181.8, 235.9] | 308.8 [267.1, 354.5] |
| One-token copy | 0.8 [−4.3, 5.9] | −8.5 [−13.1, −4.2] | −30.3 [−44.7, −18.5] |

The three Web gains over no memory were 169.2, 174.0 and 175.3. Each seed also beat both swaps. Much of the benefit was present before fitting. The gain largely leveled off by eight batches. The first change includes calibration.

| Panel | Targets | Natural loss before → after | Repeat gain | Absent penalty | Mean memory weight |
|---|---:|---:|---:|---:|---:|
| Web, 64 hosts | 53,999 | 3.5717 → 3.3989 | 338.9 | 101.3 | 9.60% |
| APNIC, 44 dates | 68,510 | 3.6905 → 3.4683 | 422.7 | 98.2 | 9.42% |
| DataCite, 31 dates | 36,896 | 3.8738 → 3.4934 | 661.7 | 95.4 | 9.85% |

Natural loss uses nats per token. Conditional gains and penalties use millinats within each stratum. When the answer was absent, the bank diverted probability away from it. When it was present, gains more than offset that cost on average. The width swap changed observed target probabilities on 18.9%, 20.2% and 22.3% of all predictions respectively. Full-distribution mean total variation was 0.0613, 0.0647 and 0.0696. Holding the mass and key scores fixed rules out a denominator change or a generic confidence signal alone as explanations for the exchange effect.

## Scope

A separate prior attention experiment found Web perplexity 35.887 with ordered access versus 35.861 without access for its blend student. Its follow-up found a Web gain of −0.043 millinats [−0.073, −0.014] for the original bank over donor banks. That experiment changed internal attention. Here an explicit output lookup delivers earlier continuations directly. This establishes a causal effect of assigning values in this predictor. It leaves learned attention, semantic retrieval and unseen-source generalization unresolved. Keep the calibrated one-token control in any future comparison.

[Derivation and design](METHOD.md) · [Aggregate estimates, intervals and seed results](scores.json)
