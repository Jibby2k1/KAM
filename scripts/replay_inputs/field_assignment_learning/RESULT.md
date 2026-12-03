# Ordered field learning composes familiar aliases across new full tables

The matched convex fits used the same 1,089 matrix coefficients, 512 complete four-candidate fitting views per panel, full-bank positive softmax loss and \(\lambda=1/32\) ridge. Each of eight panels used its own independent alias and key renamings and physical layouts. Each layout scored one query at a time against the complete Cartesian bank. A family passes only if both reversed queries pass in both layouts. All 24 registered panel-by-held-role decisions passed.

| Generated assessment | Families | Ordered strict top one | Symmetric strict top one | Ordered strict reciprocal | Symmetric strict reciprocal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar aliases, unseen 2×2 pair | 1,280 | 1,280 | 0 | 1,280 | 0 |
| Familiar aliases, unseen 4×4 inventory | 256 | 256 | 0 | 256 | 0 |
| One alias excluded from fitting | 256 | 0 | 0 | 256 | 0 |

The ordered familiar arms have minimum one-field and reciprocal margins of 0.649894 and 1.299787. Their mean held NLLs are 0.840184 on the 2×2 banks and 1.884934 on the 4×4 banks. The unexposed role ties its best one-field rival in all 1,024 views. Its reciprocal margin stays positive because the right assignment still matches the familiar field. The symbolic oracle succeeds in every view. It is the only inference arm that receives the original dictionary. Bare and literal controls tie every target. The query-blind positional score completes zero strict reciprocal families. Swapping the two query fields at inference makes the original transposed rival uniquely top in every one of the 6,144 familiar held views.

## Why the scores separate

Every ordered fit converged in three Newton steps. The maximum independent full-gradient norm was \(7.28\times10^{-13}\), and the maximum entry error against the scalar optimum was \(2.60\times10^{-12}\). The symmetric objective is stationary at the zero initialization in every panel. Each arm exposes the same 288 matrix coordinates to the empirical objective. The other 801 coordinates remain identically zero and do not occur in any fitting score.

For a fitted ordered alias, the matched entry is \(8z\) and each fitted crossed entry is \(-z\), where \(4z=(1+e^{9z})^{-1}\). Crossed entries between familiar aliases on entirely unseen edges are zero. Replacing one true field by an unseen crossed term therefore loses \(8z\). Exchanging both loses \(16z\). The one-field ties in the unexposed role follow from the missing alias row being zero. For the symmetric scorer, the score equals \(u(r)+u(c)\) with \(u(x)=(M_{ax}+M_{bx})/2\). The scorer gives transposed cells identical scores for every parameter setting. In each 2×2 fit bank the probability of either ordered off-diagonal target is \(p(a)p(b)\le1/4\), so the zero matrix reaches the minimum data loss as well as zero ridge. These conclusions concern the two declared score maps and full Cartesian inventories.

The counterfactual changes just the two crossed entries on the fixed first unseen edge in each panel. It preserves **16,384/16,384** fit logits bitwise and moves the transposed rival to unique top in all **32/32** selected held views. The mean original-target reciprocal margin becomes −2 for each panel. The ridge term increases by about 0.085067 per panel. The original fit logits leave those unseen coefficients undetermined, and the registered ridge chooses their zero extension. This establishes familiar-alias recombination under a specified inductive bias. Native transfer remains untested. The independently renamed panels check implementation invariance under renaming and physical relayout.

## Reproduce

The run used Python 3.11, NumPy 2.4.6, SciPy 1.17.1 and one BLAS thread. Give each phase a fresh output path. The second run reproduced both receipts and the generated fit-weight file byte for byte. A wrong fit-receipt hash stopped before held output.

~~~sh
shasum -a 256 -c E647_STAGE.sha256
python3.11 -B fixture_e647.py | cmp - generated-fixture.safe.json
stage=$(shasum -a 256 E647_STAGE.sha256 | cut -d' ' -f1)
fit=$(python3.11 -B run_e647.py --stage-sha256 "$stage" fit --output fit-replay)
python3.11 -B run_e647.py --stage-sha256 "$stage" held --fitted fit-replay --fit-sha256 "$fit" --output held-replay
~~~

[Prospective protocol](PROSPECTIVE_E647.md) · [Fit and development receipt](fit-v1/fit.safe.json) · [Held receipt](held-v1/held.safe.json) · [Independent generated fixture](generated-fixture.safe.json)
