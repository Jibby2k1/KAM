# Independent WikiText replication of the affine score-budget effect

The unchanged finite write comparison uses 128 new human-written articles from the same pinned WikiText-103 publisher training shard as the earlier test. The source audit excludes all 128 earlier article components, retains the original title, body and project role reservations, and checks exact 128-byte input and 129-byte source-window overlap. The new worker contains model input bytes only. This is a replication on disjoint articles within the named corpus.

Six frozen TinyStories checkpoints keep their original adaptation coefficients, prepared keys, values, output projection and ordinary-native suffix. Each fit uses the same four numerical starts and exact score-budget verification as the original study. A match requires both the post-OV write and centered terminal logits within 10% of the reference residual's corresponding nontrivial stock displacement.

| Method | Joint matches | Write matches | Centered-logit matches |
| --- | ---: | ---: | ---: |
| Affine tangent fit | 3/768 | 4/768 | 39/768 |
| Finite affine fit, same budget | 25/768 | 31/768 | 129/768 |
| Finite affine fit, fourfold budget | 513/768 | 553/768 | 544/768 |

The fourfold rate is **66.80% [63.28%, 70.31%]**. Its paired gain over the same-budget finite fit is **63.54 [60.16, 66.93] percentage points**. Both adjusted lower bounds pass the registered replication floors of 50% and 25 points, using 20,000 shared whole-article draws and equal weights across the six models. The same-budget numerical fit and tangent remain low. One view is recovered only by the same-budget fit. The two constrained searches have separate feasible initialization and optimization trajectories, so a wider feasible set need not make a finite optimizer's outcome monotone.

All components enter the original physical tolerance checks. The analysis uses no prediction key and does not alter the earlier fixed-coefficient likelihood decision. Nonmatches remain unresolved. This tests the score budget at one fixed model site on new article groups. [Previous role](../finite_affine_write_shadow/RESULT.md) · [Source protocol](PROSPECTIVE_E743.md) · [Replication protocol](PROSPECTIVE_E743_REPLICATION.md) · [Pooled receipt](assessment.safe.json)

HiPerGator source job **53990280** qualified the role. Joel RTX PRO 6000 job **53991431** completed the physical comparison.
