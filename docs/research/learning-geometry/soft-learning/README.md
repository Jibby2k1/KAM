# What does smoothing teach a decoder?

A training label usually gives all the credit to the next token in the text. Suppose a word can end in several plausible ways. Giving a little credit to the alternatives can improve the prediction. But which alternatives matter? We tested whether a decoder learns a specific relationship between consecutive tokens and whether learning that relationship improves predictions.

[Previous experiment](../count-transfer/README.md) · [Interactive lesson](https://www.raulv.dev/KAM/results.html#soft-learning) · [Mathematical results and Lean audit](proof.md)

## Two ways to be wrong

At each position form a set E of token IDs that have yet to appear in the prefix, including the current input in the prefix. Suppose the true next ID belongs to E. The model gives E mass 0.60 and assigns the correct ID 0.05 of that mass. Its probability is 0.60 × 0.05 = 0.03. Log loss splits exactly.

    −log 0.03 = −log 0.60 − log 0.05 ≈ 0.511 + 2.996.

One model might be better at judging when a new ID will appear. Another might choose better among the new IDs. We measure both components, plus the loss on targets already in the prefix. We divide each contribution by the same total number of predictions, including zero contribution where it does not apply.

H uses the observed label. On new targets the other models put seven eighths on the label and spread one eighth across E. G uses token frequencies, S uses counts conditional on the preceding ID and U uses uniform weights. All models receive the ordinary label on familiar targets. Teacher counts exclude the current 512-window fold in each training pass. They can include other windows later in that pass. No held labels contribute. A separate inference intervention puts one eighth of the conditional prediction on the same final training table for every arm.

In the loss for a new target, the coefficient of the group term stays one because the soft labels in E sum to one. The model can still change group mass through shared parameters. We verified the algebra in [Lean](Split.lean).

## Geometry on development papers

For a fixed prefix, write the model’s log probabilities over E as a vector. Subtract their mean. Any common rescaling of those probabilities disappears and every pairwise log odds difference survives. Two such centered vectors agree exactly when the original probabilities are proportional within E.

Subtract G’s centered vector from S’s. Can the count table predict the direction of this change? For each start we fit one scalar to the centered log ratio of the transition table and unigram probabilities on 128 papers. We measure the reduction in squared error from a zero prediction on the other 128. We also refit with the rows reassigned. Each prefix receives equal weight. These are two halves of an already examined development set. A predictable change in odds can exist even when the true next token gets no more probability on average.

Each attention rule uses 16 paired starts and 512 updates of 32 windows with 150 targets per window. Scores average over all 38,400 targets for each start. The fixed endpoint is update 512. We cross resampling of starts with whole papers in 100,000 draws, refitting the geometry coefficient in each draw with separate resampling of the two halves. Two-sided percentile tails use 0.025 divided by 24 for prediction components and by six for the geometric tests. We also require 13 consistent starts and stability under single-paper deletions. Earlier checkpoints are descriptive.

![Learning trajectories and outcome decomposition](learning.png)

The fraction of S versus G squared displacement explained by the aligned direction rose from 0.65% for dot and 0.42% for radial at step 32 to 8.12% and 8.16% at 512. Reassigned rows explained under 0.01% at the endpoint. Both rules passed all three geometry checks, including improvement over the reassigned control. The fitted coefficients were 0.182 [0.180, 0.185] for dot and 0.182 [0.180, 0.185] for radial. This describes how the odds changed across the eligible vocabulary. It does not measure the fraction of predictions that were correct.

| S savings relative to G in millinats per target | Dot | Radial |
|---|---:|---:|
| Mass on new targets | −0.28 [−0.84, 0.30] | −0.03 [−0.55, 0.52] |
| Choice among new tokens | +7.97 [2.07, 13.68] | +7.77 [1.79, 13.50] |
| Previously seen targets | −8.87 [−13.35, −4.82] | −9.36 [−13.72, −5.30] |
| Total | −1.18 [−10.30, 7.39] | −1.61 [−10.80, 6.99] |

The two models got better at choosing among new tokens and worse on familiar ones relative to unigram training. Both still improved on ordinary hard labels. Comparing these two interventions isolates a tradeoff that the total score misses. The fitted direction need not cause the gain. Both measurements come from development text.

[Checkpoints](path-scores.csv) · [Changes](path-changes.csv) · [Tests](path-tests.csv) · [Projection](path-geometry.csv) · [Geometry tests](path-geometry_tests.csv)

## Exchange the trained states

Two procedures produced similar perplexity. Did they get there the same way? We used pairs of decoders initialized from identical weights and trained on the same text, one with hard labels (H), one with a soft teacher (T, either S or G). At three points we fed one decoder’s entire hidden state into the rest of the other. The first letter identifies the body and the second the remaining layers. TH thus feeds a soft-trained state into the hard model.

We cut after the first block and its flag addition, after the second block, and after final normalization. All self swaps reproduced logits. For each real change we tested four random directions of the same length per token. We contrasted insertion and removal for both the state and remaining layers, both random controls, the extra combined loss of the two hybrids over the two originals, and the average of the two state effects. Across both rules, both teachers and three cuts this gives 96 comparisons. We used the same paired resampling and sign checks as above, with tails 0.025/96.

**The most interesting combination kept the hard-trained body.** Attach the unigram model’s final normalization and vocabulary classifier to it. On the development abstracts this reduced loss relative to the complete unigram model by 18.86 [10.88, 26.81] millinats per prediction with dot attention and 15.93 [7.89, 24.10] with radial. Every start agreed. The reverse combination raised loss relative to the hard model by about 70 and 68 millinats. These hybrids required two trained models.

For S, exchanging the normalized states accounted for 25.12 and 27.52 millinats under the symmetric average of insertion and removal. For G the corresponding estimates were −0.24 and 1.44 with intervals spanning zero. The average divides any interaction equally. It does not uniquely identify where the model stores a skill. No cut cleared the full localization rule requiring both directional improvements and both comparisons with random controls. These observations apply only to development papers.

[State swaps and geometry](swap-scores.csv) · [Paired contrasts](swap-tests.csv)

## A confidence control changed the interpretation

![Confidence adjustment and the individual contributions of output components](confidence.png)

We crossed the source of the body, final normalization scale, final normalization offset, vocabulary weights and vocabulary bias. Each could come from H or G. All 32 combinations reproduced the original models and both earlier hybrids at the matching settings. For each body we averaged each output parameter’s incremental gain over all 24 orders of replacement. We also removed each parameter change from the completed hybrid. The 52 comparisons across rules used the paired procedure with tails 0.025/52.

On H, the normalization scale and vocabulary matrix both received positive average credit and hurt when removed. Only reverting the normalization scale made the hybrid reliably worse than G. This is necessity for that particular combination on these papers.

We then tried simply lowering confidence. On 64 training windows, we fitted a single multiplier on the original logits to minimize KL divergence from the hybrid’s predictions, using no next-token labels. The multiplier for H averaged 0.882 for dot and 0.881 for radial. Positive scaling keeps the ranking unchanged. It gave **lower loss than the hybrid itself** by 30.94 [25.39, 36.27] and 31.40 [25.14, 37.32] millinats. Perplexity fell from 164.34 for both hybrids to 159.33 and 159.26. The comparison with scaled G remained unresolved. Matching the scale still required access to the hybrid. No scaled model was tested in the new-journal comparison.

[All combinations](factor-scores.csv) · [Average contributions](factor-credits.csv) · [Interactions](factor-terms.csv) · [Paired tests](factor-tests.csv)

## Transfer to new journals

We fixed the model comparisons before scoring. The [Europe PMC](https://europepmc.org/) frame assigned 54 additional serials to January, February and March 2025, 18 per month. We took up to 40 core open-access MED records per request in provider order without substituting empty pages. Of 1,181 distinct MED records, we retained 194 English CC BY papers from 38 previously unused journals. We capped each journal at eight papers. January supplied 61 papers from 12 journals, February 52 from 11 and March 81 from 15. Journal and month are confounded. We cannot infer temporal robustness.

No DOI, MED identifier, normalized title, available author, ORCID or journal key matched the screened history. We reconstructed the token crops and checked the ordering independently. No exact 16-piece matches appeared in 344,619 historical references, which include repeats. Shorter sequences can overlap. Each central 151-token window yields 150 predictions, for 29,100 targets per start. About 75% of targets had yet to appear in their prefix. This is a selected biomedical sample, with no guarantee about broader text.

We reproduced the original training signatures, optimizer states, teacher summaries and development scores. The primary measure is mean negative log likelihood across all targets. We resampled the 16 starts and 38 entire journals together in 100,000 draws. We weighted papers equally, checked equal-journal direction and every single-journal deletion, required 13 of 16 starts and used percentile tails 0.025/22. The 22 tests include four comparisons under each combination of attention rule and inference table, four training by table interactions and two attention by training interactions. We required at least ten millinats of savings over hard labels for a practical gain. The predecessor claim also required S to beat G and U. Hybrids and checkpoint decompositions were outside this test.

| Attention | Training | NLL | PPL | Top-1 | NLL + table | PPL + table | Top-1 + table |
|---|---|---:|---:|---:|---:|---:|---:|
| dot | Hard | 5.12524 | 168.21 | 13.95% | 5.05321 | 156.52 | 14.08% |
| dot | Transition | 5.08020 | 160.81 | 14.00% | 5.03019 | 152.96 | 14.08% |
| dot | Unigram | 5.08675 | 161.86 | 14.03% | 5.03810 | 154.18 | 14.14% |
| dot | Uniform | 5.09935 | 163.92 | 13.98% | 5.03778 | 154.13 | 14.09% |
| radial | Hard | 5.12879 | 168.81 | 13.92% | 5.05453 | 156.73 | 14.05% |
| radial | Transition | 5.08067 | 160.88 | 13.99% | 5.02947 | 152.85 | 14.07% |
| radial | Unigram | 5.08570 | 161.69 | 14.02% | 5.03641 | 153.92 | 14.13% |
| radial | Uniform | 5.10314 | 164.54 | 13.94% | 5.03975 | 154.43 | 14.05% |

Without the table, transition training saved 45.03 [37.52, 52.48] millinats per target for dot and 48.12 [40.50, 55.74] for radial over hard training. It beat uniform smoothing, yet its advantage over unigram was 6.55 [−5.14, 18.24] and 5.03 [−6.41, 17.13]. With the table, savings over hard training shrank to 23.01 and 25.07 and neither comparison with simple smoothing resolved. Both unigram and transition training exceeded the ten-millinat practical threshold versus hard labels with and without counts.

Radial improved more from its own hard-label baseline. Its additional response was 3.09 [0.71, 5.73] millinats for transition training and 4.60 [1.17, 7.79] for unigram. Radial started 3.56 millinats behind dot. The interaction measures the change from baseline. It does not establish superior final predictions. Intervals use paired starts and whole journals adjusted over 22 comparisons.

[Scores](transfer-scores.csv) · [Tests and deletion checks](transfer-tests.csv)

## Can we keep the gain without the loss on familiar tokens?

This last check returns to the original development papers. Keep every probability on familiar IDs from G. Keep the total new-token mass from G. Within that mass, replace G’s relative probabilities with those of S. This defines a valid prediction using only the prefix. It needs both decoders.

The savings over G must equal the conditional component we already measured. All papers reproduced that identity, including 7.97 and 7.77 millinats on average. This is an implementation check on the same data. The combination alone lost to G with the inference table by 41.71 and 42.47. Giving both sides the table made the two-decoder combination better by 9.04 [4.35, 13.68] and 9.07 [4.40, 13.67] millinats. It also beat S with the table.

Could a single direction substitute for S? We added 0.182 times the log ratio of transition to unigram probability to G’s eligible logits, then restored the original group mass. We rounded the fitted geometry coefficients on these papers. Loss **increased** by 21.63 [13.69, 29.34] and 21.47 [13.59, 29.12] against G without a table. Even randomly reassigned rows did better. The direction that predicts part of a change in log odds can still make a poor intervention. The geometric fit weights every eligible coordinate equally. Prediction loss depends on which token occurred and the normalization across alternatives.

[Repair results](repair-scores.csv) · [Tests](repair-tests.csv). C is the conditional replacement, A the single direction and P its reassigned control. Lowercase denotes the additional 1/8 inference table. Intervals adjust over 32 comparisons. These diagnostics use different prediction costs. They have no new-journal evaluation.
