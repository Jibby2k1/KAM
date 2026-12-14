# What survives when we remove a repetition predictor?

**A small improvement survived removal on additional stories from the same news service.** With scalar calibration, history training reduced perplexity by 1.61–1.78% against the original model and about 0.95% against a position control. Both attention rules benefited. The experiment did not test superiority of radial attention.

![Savings over the original and position controls for two readouts](wire.png)

## What changed?

For each of 16 paired starts, the original decoder (B), history model (R) and position model (P) trained for 512 steps. R received a nine-parameter predictor of whether the next token ID would be new to the prefix. P used equally many parameters for position. After training we removed those predictors. Each frozen decoder received the same calibration procedure fitted separately on the same 128 abstracts. The two readouts shift the log odds of new tokens while preserving the ratios within each group. DR uses history and decoder odds. I adds a constant to the odds on the log scale. See the [training setup](README.md).

| Readout | Savings over B | Savings over P |
|---|---:|---:|
| DR | 10.33–12.18 | 3.56–4.02 |
| I | 16.19–17.98 | 9.49–9.62 |

Ranges are point estimates in millinats per target across dot and radial attention with hard labels and transition smoothing. All total-loss contrasts in the table favored R in 16 of 16 starts. I also beat DR on each backbone. This matters because the richer readout helped on journal abstracts in a different experiment.

Under I, about 8.45–8.81 of the 9.49–9.62 millinats saved over P came from assigning mass between the new and familiar groups. The remaining 0.78–1.15 came from identifying the token within its group. This is a descriptive decomposition. The registered new-token contribution includes both terms, divided by all 17,100 targets. Of those targets, 11,194 were new within the prefix. The new-token contribution passed all comparisons, which alone cannot establish better ranking.

## What did the test rule out?

The same archived models faced one 150-prediction prefix per story. All 32 runs reproduced the previous training and calibration arrays. The registered primary rule required R to beat both controls under DR in every setting. Robustness required the same under I. We tested new-token contributions separately. Each pass required a positive interval, at least 13 positive starts, positive savings after each cluster deletion and positive equal-cluster savings. We paired starts and intact lexical clusters in 100,000 bootstrap draws with 0.025/44 per tail. All four rules passed.

We used the final 777 records in hash order from the Reuters-21578 ApteMod training partition via NLTK. We excluded 184 prior IDs, 205 short works, two internal repeats and 272 prior 16-piece matches. All 114 qualifying stories formed singleton lexical clusters at the 10% five-word overlap threshold. Shorter matches remained, including 1,649 distinct eight-piece sequences shared with fitting or calibration. Related events can cross clusters. The two largest assigned topics covered 67 stories. Deleting any one of 30 assigned topics kept savings positive against each control. This secondary check assigns the alphabetically first topic and supplies no independent topic-level confidence estimate.

Earlier news results motivated the test. Hash order says nothing about chronology. This supports replication within Reuters only. Earlier opened comparisons on books and bills failed to establish the same advantage over position.

[All metrics](wire-scores.csv) · [Paired intervals and deletions](wire-tests.csv) · [Four decisions](wire-gate.csv)
