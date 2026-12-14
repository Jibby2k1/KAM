# Will the next token repeat?

[Interactive example](https://www.raulv.dev/KAM/results.html#group-odds) · [Derivation and Lean audit](proof.md) · [Previous global calibration study](../temperature/README.md)

A decoder can guess which word is most likely inside a group and still be badly wrong about the group itself. Here the groups are token IDs present in the visible prefix and IDs absent from it. New means new to this prefix, even if that token appeared millions of times during training.

## A four-token example

Suppose the prefix contains “the” and “a”, and the remaining choices are “cat” and “dog”. The model puts 80% on new tokens. Within that set it gives “cat” 75%. Its full prediction for “cat” is 0.8 × 0.75 = 0.6. If “cat” occurs, its loss is

    −log 0.6 = −log 0.8 − log 0.75.

Changing the probability of the group and changing the relative probabilities within it have additive effects on log loss if each change leaves the other part fixed. A common odds adjustment multiplies all new-to-familiar probability ratios by the same number. It cannot reverse the order of two new tokens, but it can change which group supplies the most likely token.

If p is the original new-token probability, add a fitted offset a to its log odds.

    p′ = sigmoid(log(p/(1−p)) + a).

For an observed group indicator y, the derivative of the binary loss with respect to a is p′ − y. The curvature is p′(1 − p′). Thus an interior optimum on the fitting sample balances predicted and observed totals. Nothing forces this equality on new documents. [33 Lean results](Odds.lean) verify the identities, uniqueness on a bounded interval and rank conditions. They do not certify the statistical comparisons.

## Frozen design

The underlying decoders use paired initializations, 16 starts per attention rule and the same 512 steps of 32 windows with 150 predictions each. H uses observed next-token labels. For a new target, G, S and U allocate one eighth of the training weight among new IDs according to overall frequency, the preceding token’s smoothed transition counts or a uniform distribution, respectively. Counts exclude the current 512-window training fold. All four models use hard labels on familiar targets.

We calibrated on the same original 256 development abstracts. We kept every model and fitted value fixed for the transfer tests. The prefix includes the current input. Only training, calibration and evaluation of losses require targets. The inference code uses the prefix to define both groups.

| Code | Group probability | Conditional probabilities |
|---|---|---|
| B | From the globally calibrated decoder | Global multiplier |
| C | Constant development prevalence | Global multiplier |
| P | Development prevalence by prefix length | Global multiplier |
| I | Decoder with fitted log odds offset | Global multiplier |
| D | Same as B | Separate multiplier per group |
| J | Same as I | Separate multiplier per group |

P uses prefix lengths 1–37, 38–75, 76–112 and 113–150. We fit the global multiplier by cross-entropy on [0.25, 2], the two conditional multipliers separately on [0.0001, 4] and the intercept by binary loss on [−12, 12]. No inference count table is used in fitting. For the mixed scores, we replace one eighth of the conditional probabilities of new IDs by the training-only Witten–Bell distribution restricted to those IDs. Mass and familiar probabilities remain fixed. Each paper supplies 150 targets from a central 151-ID crop.

For each qualifying independent panel we preselected 42 comparisons. We resample starts and intact source units in 100,000 paired draws. Positive savings favor the named candidate. We require percentile intervals with 0.025/42 in each tail, at least 13 consistent starts, every single-unit deletion in the same direction, and consistent direction under equal unit weighting. Papers have equal weight in the main analysis. These intervals condition on the calibration set. The two panels have separate decisions. No pooled test can rescue a failure.

For H and S, I must beat B, C and P to establish useful group odds. J must beat B, D and I and save at least ten millinats per prediction over B for a practical combined gain. Mixed J is compared separately with mixed B. With J in place, S must beat all three other training rules for the predecessor-specific claim. Direct interactions compare the S versus H gain under radial and dot attention.

## Separating two sources of error

![Loss savings split into group odds and within-group calibration](group-odds.png)

On previously examined news, correcting the odds saved 6.00 millinats per prediction for the transition-trained dot decoder. Recalibrating the distribution inside each group then cost 20.22, leaving the combined model 14.22 worse than global calibration. The same procedure on books saved 56.21 plus 31.49. A single total would obscure why the sign changed. These are descriptive comparisons on 256 windows per source, 38,400 predictions each. See [all replay scores](replay-scores.csv) and [contrasts](replay-tests.csv).

### Is the offset fragile when history shrinks?

On a separate diagnostic we split the original development set in half. We fit on 128 papers and scored the same final 32 tokens on the other 128 (4,096 targets). At the first prediction, we supplied either 16, 32, 64 or 119 tokens of history. The prefix grew with each true token. We recalculated the new-token set at every step. A token can become new simply because its previous occurrence is no longer visible.

| Initial context | Actual new targets | Global prediction | With offset | Loss saved by offset, millinats |
|---|---:|---:|---:|---:|
| 16 | 84.59% | 93.32–93.60% | 84.19–84.34% | 51.87–56.64 |
| 119 | 58.57% | 80.19–80.67% | 60.32–60.39% | 136.58–145.12 |

Ranges span dot and radial attention with H and S training. Every fixed-offset comparison against global calibration passed the adjusted rule across these four lengths. No advantage of refitting by length cleared the threshold. Smaller effects remain possible. We resampled starts and diagnostic papers in 100,000 paired draws with tails 0.025/120, requiring 13 consistent starts and agreement across paper deletions. These papers had already been examined. The test measures sensitivity to history length within this sample.

[Horizon plot](horizons.png) · [120 contrasts](horizon-tests.csv) · [Horizon scores](horizon-scores.csv)

### What changed during training?

On the same opened 128/128 split, we calibrated each snapshot independently. We measured savings from training with the preceding token’s transition counts (S) relative to observed labels alone (H). A positive value favors S. Each entry below is a contribution to total loss per target, in millinats, at update 512 with J.

| Component | Dot | Radial |
|---|---:|---:|
| New or repeat | −0.20 [−0.96, 0.54] | 0.05 [−0.70, 0.88] |
| Which new token | 9.70 [5.72, 13.69] | 11.11 [6.92, 15.48] |
| Which familiar token | 0.51 [−1.39, 2.60] | 0.70 [−1.15, 2.69] |
| Total | 10.01 [5.19, 15.10] | 11.85 [6.73, 17.30] |

![How prediction quality changes over training](trajectory.png)

The contribution from choosing among new tokens cleared the threshold at all eight nonzero checkpoints from update 8 onward. We cannot date the onset more precisely. The final repeat decision and familiar-token contrasts remain uncertain. These are two comparisons against matched hard-label training. The difference between the two columns has no architecture test here.

Each of 220 paired contrasts uses 100,000 draws over starts and whole diagnostic papers with 0.025/220 in each tail. The rule also requires 13 agreeing starts and stable signs across single-paper deletions. A proportion differed by 1.11 × 10⁻¹⁶ between CPU and GPU. We verified the underlying integer counts exactly and checked the fractions to double precision before scoring contrasts.

[Scores](trajectory-scores.csv) · [Tests](trajectory-tests.csv) · [Timing](trajectory-timing.csv) · [Decomposition](trajectory-decomposition.csv)

## Can a model favor new tokens while hurting the correct one?

Yes. Take four equally likely choices. A and B are new. Give A a logit boost of 2 and leave B alone. The chance of a new token rises from 50% to 80.75%, yet the chance of B falls from 25% to 9.63%. The boost makes the right group more likely by promoting one of its members at everyone else's expense.

[Worked example, Fisher geometry and 23 Lean theorems](fisher.md) · [Numerical illustration](example.png)

The distinction matters for interpreting a learned direction. Even a large change in the repeat probability can come from rearranging preferences within a group. A state intervention can measure this collateral change without using the next label. Determining whether the correct token gained probability requires scoring that label separately.

## What depends on the tokenizer?

On identical text spans covering 114,956 target bytes, two equally sized BPE vocabularies gave new-token frequencies of 74.05% and 48.31%. Removing whitespace-only targets from the denominators reduced the gap to 5.21 percentage points. This changes what the model is asked to predict. It does not tell us which tokenizer predicts text better. [Segmentation, entropy and shared byte offsets](tokenization.md)

We also asked whether knowing the most recent input token ends in whitespace helps the original decoder calibrate its odds. On the 128 opened diagnostic papers, splitting each length bin by that flag saved only 0.607–0.637 millinats per token over length alone. All four estimates fell below the one-millinat minimum. Only one of 20 contrasts cleared the adjusted threshold, radial H versus the previous token’s boundary. The correction failed the requirement to beat every control in each setting.

The length bins were 1–32, 33–64, 65–96 and 97–150. Controls used a single offset, length alone, split length bins, one-byte tokens or the previous boundary. We used the same 100,000 paired draws procedure with 0.025/20 per tail. The exact-count check above also applied here. [Figure](boundary.png) · [Tests](boundary-tests.csv) · [Scores](boundary-scores.csv)

## Independent source checks

Of 90 preassigned Europe PMC journal-month requests for January through March 2025, 87 returned, 15 of them empty. Three exhausted the retry limit. We checked 1,313 records and retained 257 English CC BY abstracts in 57 new journal clusters, at most eight per cluster. We screened prior title, identifier, author and journal aliases, checked repeated text spans and independently reconstructed the panel. We found no exact 16-piece match to previously screened material. Shared publishers, shorter common phrases and imperfect author identification remain possible. Each journal contributed only one month, so time and journal effects cannot be separated. Results apply to these 38,550 targets. Uncertainty uses journal clusters.

The independent NLP comparison failed admission. From the [2025 NAACL long papers](https://aclanthology.org/volumes/2025.naacl-long/), 577 of 637 matched a prior author key. Metadata, text and overlap checks reduced the 60 remaining candidates to 51. The minimum was 80. We scored none of them and made no substitution. This leaves transfer across new genres unresolved.

## Reading a prediction and changing one

We used 128 development papers to fit each predictor and held out 128 for these diagnostics. All models used the same observed prefixes. In the readout comparison the two within-group distributions stayed fixed. Every improvement in binary log loss therefore translated exactly to an improvement in token loss.

- V uses visible features including length, distinct counts, recent novelty, current token statistics and the mass assigned to absent tokens by training counts.
- Z reads the 192 coordinates of the last normalized hidden state.
- O combines V with the decoder’s own globally calibrated log odds. R adds the state coordinates to O.
- C, P and I are the constant, length-only and offset controls above. Here P uses bins ending at 32, 64, 96 and 150.

V, Z, O and R use logistic regression with standardized inputs and a 0.005 squared slope penalty. Across H, G and S on both attention rules, Z lost to V by 89.45–92.03 millinats per target. O saved 38.64–39.31 over I. Adding the hidden coordinates to O saved just 0.55–0.71, with all six adjusted intervals crossing zero. Neither state-based alternative passed the rule requiring consistent gains of at least five millinats. [Dot calibration](dot.png) · [Radial calibration](radial.png) · [60 comparisons](head-tests.csv) · [Scores](head-scores.csv)

### Does the decoder use the same direction?

![Probe steering and collateral movement](steering.png)

We moved the final normalized state along the unit direction that increases Z, correcting the coefficients for input standardization. For each start we compared eight random directions perpendicular to Z. These leave the probe unchanged. We used positive and negative steps of unit length, then repeated the comparison at local Fisher length 0.10. We evaluated the original uncalibrated vocabulary decoder at each edited state. An artificial state can lie outside the set of naturally normalized states. These interventions show how the decoder responds locally.

In all four H and S settings the learned direction moved the log odds more than the average absolute response to the controls at both scales. The derivative was positive on 87.7–89.5% of prefixes averaged over starts. Only 8.88–9.17% of the local Fisher energy went to new-versus-familiar odds on average, compared with 4.96–5.27% for the controls. At matched Fisher length the learned direction shifted more probability between groups and incurred less conditional KL than the controls. Yet conditional movement dominated the total. A direction can be more selective than random while still changing many other preferences.

[Local geometry](local.csv) · [Finite edits](direction-scores.csv) · [52 contrasts](direction-tests.csv) · [Decisions](gate.csv)

Both studies used 16 paired starts and 100,000 paired draws over starts and whole diagnostic papers. The two families used tail probabilities 0.025/60 and 0.025/52, with at least 13 agreeing starts and stable signs after deleting any single paper. Both use previously examined papers. Neither establishes generalization.

## What transferred to the new journals?

The table uses the unassisted decoder, with no inference count mixture. NLL is mean natural-log loss per target. PPL is its exponential. Top-1 and mean reciprocal rank measure ordering. Brier is the sum of squared probability errors over vocabulary entries per prediction. Higher accuracy and rank scores are better. Lower losses are better.

| Attention | Training | Calibration | NLL | PPL | Top-1 | MRR | Brier |
|---|---|---|---:|---:|---:|---:|---:|
| dot | H | B | 5.02788 | 152.609 | 13.58% | 0.2189 | 0.9410 |
| dot | H | J | 4.91751 | 136.662 | 13.99% | 0.2261 | 0.9390 |
| dot | S | B | 5.01015 | 149.926 | 13.63% | 0.2197 | 0.9410 |
| dot | S | J | 4.90578 | 135.068 | 14.05% | 0.2269 | 0.9390 |
| radial | H | B | 5.03019 | 152.961 | 13.50% | 0.2184 | 0.9411 |
| radial | H | J | 4.91801 | 136.730 | 13.95% | 0.2258 | 0.9389 |
| radial | S | B | 5.01013 | 149.925 | 13.61% | 0.2197 | 0.9409 |
| radial | S | J | 4.90446 | 134.891 | 14.04% | 0.2269 | 0.9388 |

For both training rules and both queries, the odds adjustment beat global calibration and both prevalence controls. J beat B, D and I and passed the practical threshold. For S, the savings over B split into 83.47 from the odds and 20.90 from the conditional distributions for dot, and 84.89 plus 20.78 for radial. Values are millinats per target, rounded separately.

With J, S beat H, G and U without inference counts. Savings versus H were 11.74 [8.09, 15.67] for dot and 13.54 [9.43, 17.81] for radial. With the inference mixture, S still beat G and U. Its advantage over H was unresolved at 0.07 [−2.78, 3.18] and 1.31 [−1.93, 4.69]. This overlap in benefits is consistent with both methods exploiting related transition statistics. It does not prove that they use identical information.

The extra S versus H gain for radial compared with dot was 1.81 [−0.09, 3.71] without counts and 1.24 [−0.45, 2.90] with counts. Neither interaction passed. Calibration transferred within this source family. No attention-specific improvement follows.

[96 score rows](journal-scores.csv) · [42 contrasts](journal-tests.csv) · [Mean fitted coefficients](journal-coefficients.csv) · [Probability bins](journal-reliability.csv)

### Did the extra movement damage actual predictions?

![The cost of a probe edit compared with matching only its group probability](matched.png)

The finite-step experiment uses P for a probe edit and M for its matched offset. Here P is distinct from the earlier prefix prevalence control. Starting at global calibration B, we took one step along the probe toward the fitted odds adjustment I. The step divided the desired log odds change by the local slope and capped the local Fisher length at 0.10. Zero slope gave a zero step. We measured the actual change and added exactly that amount to every new logit of B to construct M. The two outputs now have the same probability of the correct group, so their difference in token loss comes entirely from within-group movement.

| Extra loss from state editing versus M, millinats per target | Dot | Radial |
|---|---:|---:|
| H | 4.43 [1.62, 7.32] | 4.11 [1.35, 7.00] |
| S | 6.88 [4.08, 9.80] | 6.52 [3.80, 9.43] |

On 19,200 predictions per fit (14,300 new and 4,900 familiar), the correct group gained probability on about 26% of predictions relative to B. Among **those improvements**, the correct token lost probability 30.8–31.7% of the time, or 8.0–8.2% of all predictions. The familiar contribution to excess loss cleared the threshold in all four settings. The new contribution remained uncertain.

The probe beat eight perpendicular random directions given the same realized Fisher length and a sign chosen toward I. It lost to the direct offset I and to M. It did not incur demonstrably more conditional damage than the shams. This shows a cost of this state intervention compared with a direct output adjustment. It does not establish a defect unique to the learned probe.

We used the same 128 fitting and 128 opened diagnostic papers, 16 paired starts, 100,000 paired draws, 32 comparisons and 0.025/32 per tail. We retained the sign and deletion requirements and exact count verification. **Positive here means additional loss.** [Tests](matched-tests.csv) · [Scores and conflict denominators](matched-scores.csv)
