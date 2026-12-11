# Do frozen readers use game statistics to predict native recaps?

SportSett pairs human-written basketball recaps with box scores. On 400 opened 2017 validation games, 113 meet a conservative token-level rule for explicit player and points mentions. The points value must be unique in the supplied player-points table and cannot already occur before the target in the recap. Four format canaries precede 48 hash-selected games. The masks replace only the numeric tokens for either the linked points cell or a different player's points cell with a different value of the same width. All continuation IDs and outside-mask token positions are identical. Each endpoint scores 48 linked tokens and 18,494 recap tokens. Pair games across three frozen reader endpoints. [SportSett paper](https://aclanthology.org/2020.intellang-1.4/) · [Admission counts and hashes](SPORTSETT_EVIDENCE_ADMISSION.json)

| Paired negative log likelihood difference, nats per token | Protected | Flash |
| --- | ---: | ---: |
| Recap-only minus full table, linked | 2.513 [2.174, 2.923] | 2.509 [2.169, 2.920] |
| Linked-cell mask minus matched sham, linked | 3.318 [2.999, 3.660] | 3.295 [2.979, 3.630] |
| Linked-cell mask minus matched sham, other | −0.0075 [−0.0089, −0.0061] | −0.0070 [−0.0084, −0.0055] |
| Recap-only minus full table, all recap tokens | 0.108 [0.099, 0.118] | 0.112 [0.103, 0.121] |

Both readers pass the prespecified development gates. Removing the linked cell has a much larger effect on its exact numeric mention than on ordinary recap tokens. This identifies a second domain where the frozen readers use supplied numerical evidence. The selected points mentions support a causal comparison across paired inputs. No weights were fitted on this source, and the held 2018 season remains unopened. [Per-seed effects and paired bootstrap](SPORTSETT_EVIDENCE_RESULTS.json)

A separate prefix-only audit counts all times a complete player name and scoring phrase appear before the next prediction. Of 445 triggers, 306 lead to an explicit points mention matching the box score. A “scored” rule alone fires 18 times and matches 7. A predictive policy needs to distinguish these candidates before it sees the number or unit. [Trigger denominators](SPORTSETT_PREFIX_AUDIT.json)

## Is the lookup opportunity visible in the prefix?

Fit a small binary forecast on 489 triggers from 600 sampled 2014–2016 games. Evaluate both false and true triggers on 400 separate 2017 games, with 445 triggers in total. The endpoint is whether the next words give the player's actual points value, followed by the explicit unit. All features are available before the prediction. The feature comparison starts with the phrase alone, then adds the points magnitude, whether another box-score row shares the same number, and whether the number has appeared earlier in the recap.

| Forecast | Game-averaged binary log loss | Brier loss |
| --- | ---: | ---: |
| Constant | 0.929 | 0.361 |
| Phrase alone | 0.659 | 0.224 |
| Phrase and table features | 0.559 | 0.187 |

The table features reduce binary log loss over phrase alone by 0.100 [0.071, 0.129] and Brier loss by 0.037 [0.026, 0.048]. This tests whether the prefix can predict an opportunity to use the lookup. A full prediction test must measure what changes when this forecast controls actual next-token probabilities. The 2018 season was not accessed. [Complete paired forecast results](SPORTSETT_PREFIX_FORECAST.json)

A copy branch only improves its expected log score when it adds probability the native model is missing. [Exact comparison and worked example](COPY_EXCESS.md)

## The reliability of the same phrase changes by season

In the sampled earlier seasons, 30.5% of active prefix triggers lead to an exact value followed by “points”. In the opened 2017 sample, 68.8% do. All seven trigger phrases occur in both roles. A symmetric decomposition of the 38.3 percentage point change assigns 13.2 points to changes in phrase frequency and 25.1 points to changes in the match rate within the same phrase. For example, after a valid player name and “had”, the match rate is 31/204 in the fitting sample and 106/175 in the 2017 sample. This describes the two samples and does not identify why their writing patterns differ. It makes season separation relevant to evaluating a copy policy and its calibration. [Phrase counts and exact decomposition](SPORTSETT_SEASON_SHIFT.json)

## Fixed copy weights select zero

Compare a frozen reader with constant, phrase-gated, and phrase-plus-table-gated copy. In each policy, interpolate the native distribution over the next token window with a point mass on the proposed number. Only earlier-season data select the maximum copy weight. Zero is an available choice. The exact token boundary check retains all 489 fitting triggers and 445 opened 2017 triggers. In 2017, 312 windows contain the proposed numeric string, and 133 contain a different continuation. This numeral-only event includes six more hits than the narrower explicit points-mention label.

Across three endpoints and both attention modes, all 18 fitted policies select zero. The opened comparison therefore exactly reproduces the frozen probability on every case and misses the prespecified improvement gate. The result shows that improved eligibility prediction did not turn into a likelihood gain through this fixed-dose copy mechanism. The 2018 season remains sealed. [Full scores, selected doses and support counts](SPORTSETT_FIXED_COPY_RESULTS.json)

## Chronologically valid stale values

Across the same 400 opened 2017 games, there are 100 explicit current points mentions for which the same player's strictly earlier previous game supplies a distinct total of the same character width. They span 90 current games and 87 distinct earlier games. This supplies candidates for a temporal evidence test with both values attached to the same player. The counts precede tokenization and frozen scoring. [Candidate and source audit](SPORTSETT_STALE_POINTS_INTAKE.json)

## A copy policy adjusted for the model's native odds

The frozen candidate probability is available from forced next-token scoring of the proposed number, including when the original recap goes elsewhere. Fit three calibrators on the earlier seasons: native candidate odds alone, native odds plus the table eligibility score, and a parameter-matched control with that score shuffled. Each can only raise the native candidate probability. Score every admitted trigger and report the full-recap effect over all 400 opened 2017 games.

| Game-paired metric | Protected | Flash |
| --- | ---: | ---: |
| Table plus native odds over frozen, nats/triggered window | 0.0223 [0.0132, 0.0334] | 0.0092 [0.0043, 0.0139] |
| Native-only and shuffled controls over frozen | 0.0000 | 0.0000 |
| Added loss on incorrect windows | 0.0196 [0.0050, 0.0378] | 0.0156 [0.0039, 0.0301] |
| NLL gain over all recap tokens | 0.000051 | 0.000017 |

![Game-paired native-aware gain alongside the added loss on incorrect triggers](../demo/sportsett-native-odds.png)

The table feature adds predictive information on these triggered windows. At the scale of a full recap the measured gain is much smaller. Flash falls below the 0.01 nats/window target used for advancing copy mechanisms in both modes, so we retain the unopened 2018 season. [Full native-odds comparisons](SPORTSETT_NATIVE_ODDS_RESULTS.json)

A separate diagnostic explains the earlier zero choices. Every earlier-season mean derivative at zero is negative, so no positive fixed dose improves the corresponding pooled empirical concave curve. One protected endpoint with table gating has a small positive derivative despite selecting zero on the grid. In opened 2017 the table-gated derivative changes sign, illustrating why changing the dose using these same games would answer a different question. [Complete dose curves and per-seed derivatives](SPORTSETT_COPY_DOSE_DIAGNOSTIC.json)

## Preserving the probability of all other strings

Restrict probability redistribution to numbers in the game table with the same token length and common prefix as the proposed player total. The total probability of this set stays fixed; each sequence outside it retains its exact native probability. Earlier seasons select the copy weights. The same 445 development windows include 132 outside the table support, 312 correct player numbers, and one incorrect number inside the table support.

| Game-paired metric, nats/window | Protected | Flash |
| --- | ---: | ---: |
| Table-gated copy over frozen | 0.0174 [0.0084, 0.0291] | 0.0032 [0.0017, 0.0050] |
| Table gate over constant dose | 0.0085 [0.0042, 0.0142] | 0.0020 [0.0012, 0.0031] |
| Table gate over phrase gate | 0.0085 [0.0047, 0.0134] | 0.0016 [0.0007, 0.0029] |
| Added loss when deliberately substituting an incorrect supported number | 0.6841 [0.6344, 0.7325] | 0.2889 [0.2687, 0.3088] |

The wrong-lookup stress test uses 209 games, holds the cutoffs fixed, and substitutes the preselected wrong-player number at sites where the original lookup was correct. Both modes miss the development gate. The exact preservation property covers 132 observed strings outside the set. Reliability on incorrect lookups **within** the set needs its own test, and the one naturally occurring supported miss is insufficient to estimate it. [Complete support scores and controlled stress comparison](SPORTSETT_CONSERVED_COPY_RESULTS.json)
