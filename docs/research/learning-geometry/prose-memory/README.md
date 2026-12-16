# When a two-symbol cue helps on ordinary prose

A small Web-trained dot decoder benefited from an inference-time memory rule on two previously examined publishers. The exact continuation mattered. Permuting which earlier cue led to each stored symbol turned the improvement into a loss. The result survives removing whitespace-only symbols from both the cue and the stored answers.

![Measured change in log loss for each cache variant](prose.png)

[Where the gains concentrate](../memory-coverage/README.md) · [A causal memory gate](../memory-online/README.md)

## What transferred

[Scores](scores.csv) · [Paired contrasts](tests.csv)

Use the three language checkpoints (starts 5111–5113) at update 256 with full attention. Each model trained on 16,384 Web windows of 64 targets. Keep every weight fixed. At prediction time, find earlier occurrences of the two current symbols with an already visible continuation. Mix the observed continuation frequencies into the decoder's predicted probabilities with weight 0.491–0.493, as previously fitted on [2,236 separate Web and software windows](../memory-odds/README.md). The cache activated on 2,599 APNIC and 1,441 DataCite targets. With no prior match the probabilities stay unchanged. Reset memory every 65 symbols.

| Source | Dates | Targets | Perplexity plain → cache | Top one plain → cache | Millinats saved per target | Savings on nonwhite targets |
|---|---:|---:|---:|---:|---:|---:|
| APNIC | 44 | 36,800 | 69.72 → 67.01 | 34.58% → 35.41% | 39.68 [26.10, 53.97] | 56.13 [36.04, 77.57] |
| DataCite | 31 | 20,480 | 79.07 → 76.06 | 32.95% → 33.71% | 38.92 [21.24, 60.23] | 54.99 [29.74, 85.34] |

All four contrasts passed the 2 millinat threshold per start with positive adjusted lower bounds. Perplexity exponentiates the mean log loss across tokens and starts. Intervals are paired bootstrap percentiles from 20,000 publication-date draws with four-way Bonferroni adjustment, conditional on the models. Related articles may reduce effective sample size. [Omitting one archived family](sensitivity.csv) at a time kept mean savings above 35 millinats for both panels. APNIC has only three family labels. Results concern these opened windows and cannot establish a publisher-independent generalization rate.

## Is the improvement formatting?

No target in either panel was a single space after another single space. Only 2.80 and 1.76 of the overall millinats saved came from pure whitespace targets on APNIC and DataCite. The decoder input always stays intact. Even when the cache switches off for any whitespace-only symbol in the cue or in any matching continuation, the rule saved 21.05 and 27.40 millinats per total target. That stricter filter activated at only 274 and 161 positions. Its savings are concentrated. Tokens containing punctuation or both whitespace and text can still contribute. This test does not identify semantic understanding.

[Controlled results](sham.csv). For each prediction leave the decoder, activation and number of matching slots fixed. Imagine randomly permuting the observed continuations among all earlier slots inside that prefix. On the filtered test shuffle only among non-whitespace payloads. If n eligible slots include a copies of the true symbol and k slots match, the number of correct continuations under the shuffle has probability

    P(J = j) = choose(a,j) choose(n−a,k−j) / choose(n,k).

Average log loss over this distribution. The comparison asks what happens when the memory loses its specific association while keeping the available continuations. Relative to this shuffled control, correct pairings saved 77.00 [62.20, 92.67] and 77.74 [58.21, 101.23] millinats. Filtered savings were 24.30 [17.21, 32.05] and 31.21 [20.00, 45.07]. These four adjusted comparisons are exploratory, after the main comparison. This intervention concerns the explicit memory outside the frozen network.

## Why calibration matters

[Scores](depth.csv) · [Weights](depth.json). Applying the two-symbol weight unchanged to a one-symbol memory cost 94.48 and 83.17 millinats. Its own calibration weight was only 0.200–0.203. This restored a net gain on both panels.

| Millinats saved over plain | One-symbol cache | Two-symbol cache | Three-symbol cache | Two-symbol count spline |
|---|---:|---:|---:|---:|
| APNIC | 22.08 | 39.68 | 22.62 | 36.21 |
| DataCite | 28.60 | 38.92 | 21.11 | 33.22 |

The two-symbol cache had the largest mean gains, yet the claim that it consistently beats the alternatives failed. Six-way adjusted intervals included zero for the difference from the spline on APNIC and from the one-symbol cache on DataCite. Cue length changes how much weight the observed distribution merits.

## Source and replay audit

Use every previously retained window from the APNIC and DataCite tapes, taking its final 65 token IDs. The 575 and 320 selected windows map back to the archived source group and token sequence. Tokenization and fit rosters matched the training seal. Neither publisher's domain hash appeared among 3,887 training hosts or the two 768-host Web calibration rosters. There were zero matching sequences of 32 consecutive IDs in retained 129-token windows against training records, memory calibration, the four documentation panels, or other retained evaluation windows. This screen cannot exclude shorter repeated material, common facts, or paraphrases. The publishers were used for other readers in earlier studies.

The CPU audit reconstructed all 2,236 calibration windows exactly and checked the cropped nine-symbol reference logits of the 2,046-symbol decoder to within 0.000003. That replay checks the cropped reference only. The full-context run used the same weights. Independent enumeration matched the continuation counts. A separate probability implementation on 228 active seed-position cases agreed within 3×10⁻¹⁵ per candidate. Inactive predictions were identical. All 240 toy shuffle distributions matched exhaustive enumeration. [Intake](intake.log) · [Checks](audit.log).

This tests an explicit inference-time memory. The result gives no evidence of improved pretraining or KAM superiority.
