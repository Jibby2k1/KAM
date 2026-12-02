# Localize a learned alias response in query and key scores

We reloaded all 60 generated-development E322 checkpoints and compared pairs with the two alias assignments swapped. The answer positions and role definitions remained fixed. The narrow diagnostic asks whether a single head's scores for the same two candidate slots strictly reverse to favor the requested slot across both paired inputs. The original full-output strict criterion is separate. [Matched address-supervision results](../contextual_address_supervision/README.md) · [Prospective diagnostic](PROSPECTIVE_E332.md)

| Width-48 second-block score diagnostic | Strict reversals |
| --- | ---: |
| True-address supervision | 5,114 / 61,440 · 8.32% |
| Answer-only training | 636 / 61,440 · 1.04% |
| Trained sham-address supervision | 385 / 61,440 · 0.63% |

True supervision improves this score measure by **7.29 [7.04, 7.53] points** versus answer-only and by **7.70 [7.41, 7.94]** versus trained sham. The same fixed-seed contrast is favorable in all five seeds. The true-swap versus nonrequested-swap difference is **+2.12 [1.87, 2.35]** points. Width 48 passes the diagnostic. Width 80 misses the registered five-point effect versus trained sham.

Of the 5,114 true-trained successful reversals, changing the candidate-key difference alone at either fixed query is sufficient in **5,055** cases, or **98.85%**. A query-only contrast at both fixed key settings is sufficient in **3** cases. The remaining **56** qualify through neither contrast. This is a conditional count of score comparisons. The two other training arms have similarly key-dominated rare successes. A separate E322 metric measures attention mass and puts true and sham training closer together.

The true-trained shuffled-target check reverses **8.56%** of the width-48 pairs, while the true-trained sham-address mask reverses **8.47%**. These descriptive sensitivities leave assignment specificity unresolved. No complete eight-pair strict equality effect appears, and the parent W48 reader's strict four-view equality stays at or below **1.20%**. The old held role remained closed. The next causal check moves only the requested candidate-key rows from a paired input and measures whether the answer follows. [Lean score displacement identity](../alias_margin_displacement_lean/README.md)

HiPerGator generated canary 53805620 passed. The immutable CPU authorization replay ran as 53806243 after correcting the canary filename. All 60 frozen L4 reads from array 53806518 and its independent CPU aggregate 53806519 succeeded. [Safe aggregate and provenance](aggregate.safe.json)
