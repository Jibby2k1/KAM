# Copying token values versus reading contextual state

Adaptive copying gives the strongest cropped-context result on the fresh web split. Adding a weighted average of historical hidden states to a bounded probability write does not beat either copying or the equal-parameter token-identity head. The contextual model has measurable geometry, but the same-token donor replacement does not show a reliable beneficial use of that geometry.

## One change in stored value

For each fixed lexical address, the copy reader recovers its token and the contextual reader can recover its final-layer state at that occurrence. Both use the same frozen SmolLM2-135M backbone and fixed weights over 24 candidate addresses. The historical state includes the stored token and everything causally visible to it. The short input is the final 256 positions of the full 1,023-token forward, leaving absolute positions and 128 scored targets per example unchanged.

The learned adapters use a common 48-dimensional orthonormal coordinate system. Query-only feeds the current projected state through both input slots. The token-identity and contextual arms use the same write parameters and replace the second stream respectively with projected token embeddings or contextual states, averaged with the shared address weights. Reconstruction adds supervision from the projected long-minus-short state during training. The equal-head comparison competes with a direct adaptive copy gate whose proposed distribution comes from lexical values. All three paired seeds see the same host subsample and training minibatches across arms. Validation selects one of four snapshots and picks step zero for the plain contextual and query heads in all seeds. Reconstruction selects steps 1,024, 128 and 128.

The new web evaluation has 65,536 targets across 512 exact hosts not used in any earlier web tape, drawn from the same pinned shard and protected by exact overlapping-prefix exclusions. The supplemental temporal role uses 65,536 targets in eight fixed Federal Register issues published from June to September 2026, unused in the earlier book and regulatory controls. Federal Register intervals resample issues. Book and old regulatory panels are reported separately as previously opened diagnostics. Exact host and prefix separation does not establish publisher ownership or model pretraining membership.

The contextual arms send mass into a normalized menu of the local top 32 and lexical tokens. The gate can move at most 13.93% of the local distribution, ensuring no outcome loses more than 0.15 nats of probability-relative log loss. The earlier [Lean KL bound](../frozen_pretrained_source_utility/FrozenCacheKLBudget.lean) applies. The learned copy control writes only through lexical values. On misses this can penalize the true token through the mixture floor even when the gate is better overall.

## Next-token likelihood

Every cell has NLL in nats per token followed by perplexity. Lower is better. All columns on each row use identical targets.

| Panel | Targets / groups | Cropped | Fixed copy | Adaptive copy | Query | Identity | Context | Reconstruction | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh web | 65,536 / 512 | 2.78894 (16.264) | 2.77436 (16.028) | 2.76934 (15.948) | 2.78864 (16.259) | 2.77829 (16.091) | 2.78864 (16.259) | 2.78817 (16.251) | 2.65182 (14.180) |
| New Federal Register | 65,536 / 8 | 2.48471 (11.998) | 2.40884 (11.121) | 2.39298 (10.946) | 2.48393 (11.988) | 2.42486 (11.301) | 2.48393 (11.988) | 2.47956 (11.936) | 2.13441 (8.452) |
| Opened web | 65,536 / 417 | 2.74880 (15.624) | 2.73314 (15.381) | 2.72811 (15.304) | 2.74847 (15.619) | 2.73752 (15.449) | 2.74847 (15.619) | 2.74808 (15.613) | 2.61557 (13.675) |
| Opened books | 98,304 / 8 | 3.35858 (28.748) | 3.35323 (28.595) | 3.35060 (28.520) | 3.35852 (28.746) | 3.35807 (28.734) | 3.35852 (28.746) | 3.35986 (28.785) | 3.25243 (25.853) |
| Opened Federal Register | 98,304 / 8 | 2.52144 (12.447) | 2.43092 (11.369) | 2.41136 (11.149) | 2.52057 (12.436) | 2.44884 (11.575) | 2.52057 (12.436) | 2.51588 (12.378) | 2.13591 (8.465) |

## Held comparisons and the same-token donor test

Positive deltas favor context. Intervals resample held hosts or issues. The larger seed-and-group interval is recorded in the JSON when it differs.

| Panel | Arm | vs. adaptive copy | vs. identity | vs. query | Earlier donor loss increase |
| --- | --- | ---: | ---: | ---: | ---: |
| Fresh web | Context | -0.0192990 [-0.0243000, -0.0150509] | -0.0103504 [-0.0132556, -0.0077142] | -0.0000008 [-0.0000016, +0.0000000] | -0.0000003 [-0.0000008, +0.0000002] |
| Fresh web | Reconstruction | -0.0188301 [-0.0236315, -0.0147064] | -0.0098815 [-0.0125912, -0.0074178] | +0.0004682 [+0.0000791, +0.0008725] | -0.0001474 [-0.0002555, -0.0000403] |
| New Federal Register | Context | -0.0909477 [-0.1004439, -0.0817329] | -0.0590715 [-0.0670969, -0.0515034] | -0.0000019 [-0.0000025, -0.0000011] | -0.0000000 [-0.0000006, +0.0000004] |
| New Federal Register | Reconstruction | -0.0865721 [-0.0955428, -0.0778331] | -0.0546959 [-0.0623196, -0.0475792] | +0.0043737 [+0.0035258, +0.0050555] | -0.0000083 [-0.0001382, +0.0001311] |

Neither contextual arm advances. The two arms improve over token identity on copy misses while still trailing untouched cropped context on those targets. The source contrast therefore measures a smaller miss penalty than the identity writer incurs. It does not establish recovery of missing evidence. On the fresh web panel the exact-copy bank contains the next token on 23.2% of targets and the common vocabulary menu contains it on 85.9%. On the new regulatory panel the corresponding values are 42.7% and 89.0%.

The donor edit is possible on 60.8% of fresh web targets and 72.1% of the new regulatory targets. It changes the historical states on a mean 42.5% and 57.5% of rating mass respectively, while leaving each stored token, address weight, and total written mass equal. For the plain contextual reader the exact-token replacement has effectively zero effect. For the reconstruction head it slightly *improves* loss on fresh web and is unresolved on the later issues. Earlier alternatives vary in surrounding text and age, so the result is specific to this intervention. The identity control is unchanged by construction and checked in the evaluator.

## What the projection preserves

On fresh web, the participation ratio in 48 coordinates is 13.04 for the weighted source states, 7.71 for the projected token-identity stream, and 20.76 for the full-minus-cropped teacher. Two-dimensional PCA preserves some source pair distances (Pearson correlation 0.773 with the 48-dimensional distances), while a fixed random view preserves less (0.489). The same point cloud looks different under the two views. The figures provide no evidence of a loop or of functional specialization. The replacement test directly measures whether the readout consumes a same-token contextual difference.

In the decoder subspace, two projected output rows with the same coordinates receive the same logit increment from every write. If the rows differ, writing along their difference changes their relative scores by the squared distance between the two rows. With equal baseline logits, common softmax normalization and a positive common mixture preserve this ordering. [Lean](ProjectedValueWrite.lean) verifies the four finite-dimensional statements. They establish representational capacity for a pair in this fixed subspace. The ability to learn which direction to write remains an empirical question.

## Opened rank and write diagnostic

A separate teacher computes the true frozen full-minus-cropped state from each causal prefix. It compares an orthogonal projection onto the original random 48-dimensional subspace with the leading 48 directions of the uncentered training-difference second moment, and with the full state. For each direction it tests a full-vocabulary logit correction, a bounded mixture over the full vocabulary and a bounded mixture restricted to the original menu. The teacher has access to the whole causal context. These results measure what could reach the output through the specified channel.

Percentages are the fraction of the cropped-to-full NLL gap recovered.

| Opened panel | Direction | Energy retained | Full-vocabulary logit correction | Capped full-vocabulary mixture | Capped menu mixture |
| --- | --- | ---: | ---: | ---: | ---: |
| Web validation | Random 48 | 8.7% | 2.7% | 2.6% | 1.7% |
| Web validation | Training PCA 48 | 55.0% | 28.4% | 10.1% | 8.0% |
| Web validation | Full width | 100.0% | 100.0% | 48.9% | 36.3% |
| Prior Federal Register | Random 48 | 8.6% | 9.6% | 3.2% | 4.2% |
| Prior Federal Register | Training PCA 48 | 54.1% | 32.6% | 11.8% | 12.4% |
| Prior Federal Register | Full width | 100.0% | 100.0% | 56.9% | 47.7% |

The equal-rank training basis retains much more of the true update than the fixed random directions. Even the full-width state recovers only 36–48% with both probability constraints. On copy misses, the combination of the learned basis, cap and menu fails to restore loss in both opened panels. The experiment localizes several limitations in the tested value path without showing that a trainable adapter can predict the teacher.

Both held aggregates reproduce byte for byte in isolated HiPerGator scoring. Captures and training use RTX PRO 6000 GPUs. No Bala reservations were needed. This study reports ordinary next-token likelihood and perplexity with a frozen backbone. Classic benchmark and end-to-end pretraining results remain separate.

[Protocol](PROTOCOL.md) · [Fresh temporal protocol](temporal/PROTOCOL.md) · [Held aggregate](receipts/result.json) · [Temporal aggregate](receipts/temporal/result.json) · [Teacher protocol](teacher/PROTOCOL.md) · [Teacher aggregate](receipts/teacher/diagnostic.json) · [GPU receipts](hpg-receipts.txt) · [Lean axiom audit](ProjectedValueWrite.audit)

The launchers reference preprocessing and base capture helpers from the immediately preceding frozen study. Stage the files from [the frozen SmolLM2 replay](../frozen_pretrained_source_utility/) alongside its frozen checkpoint, exact scanner, native tapes and earlier transfer tapes. Stage this package into a separate study folder. Reacquire raw temporal XML from the pinned issue URLs in the temporal receipt before running the optional dated preparation. Raw XML, activation arrays, tapes, and backbone weights are supplied by those acquisition steps.

A [follow-up oracle](floor_write/RESULT.md) compares three vocabulary-wide probability writes under the same pointwise cap and checks the optimality of the KL projection in Lean.
