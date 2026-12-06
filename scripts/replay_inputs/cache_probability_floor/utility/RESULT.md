# Authenticity and next-byte utility point in different directions

Holding the records and their total weight fixed, a source-aware scorer trained on native next-byte loss saved **0.00159 nats/byte on WikiText** and **0.00626 on Senate text** after the same probability repair. Training the same six-feature head to detect artificial record edits gave worse native predictions on both panels. These are previously opened diagnostic cohorts. Fit and calibration used disjoint Wikipedia articles, and no new held-source claim follows from this comparison.

## The candidate bank has room to improve

A label-aware oracle reranked existing records by their emitted bytes. It changed no address, membership decision, near slot or total distant mass. The bounded arm multiplies the correct far weights by 2 and the other far weights by 0.5, then restores the same total weight. The full arm gives the entire distant mass to a matching slot when one exists. When no distant slot matches, both leave the row unchanged.

| Opened native panel | Target bytes | Distant target present | Bounded oracle gain | Full hit-only oracle gain |
| --- | ---: | ---: | ---: | ---: |
| WikiText | 57,344 | 69.0% | 0.03963 [0.03850, 0.04082] | 0.10542 |
| Senate | 32,768 | 71.9% | 0.05124 [0.04976, 0.05318] | 0.13548 |

Positive gains are nats saved per byte versus the unverified read after enforcing the pointwise 0.15-nat loss cap. Intervals resample whole documents with seeds kept paired. The oracle sees the true byte and supplies a ceiling on hit rows. It cannot establish that the required ranking is learnable.

![Held-fixed probability headroom and coverage of the target byte in the distant candidates](../../../../docs/demo/media/oracle-headroom.png)

## How the learned directions differ

The fit uses three paired 32-article training subsets, the same four- or six-feature widths across objectives, and the same 20 held-out development articles as the earlier verifier. For the utility arm, train against ordinary next-byte NLL and choose the strength on protected native NLL. The frozen authenticity arm had previously selected on mixed clean and edited data, so this comparison changes the training and selection targets together. Every utility arm selected the top of the allowed strength grid.

| Opened panel | Authenticity, with source context | Next-byte utility, with source context | Next-byte utility, query only |
| --- | ---: | ---: | ---: |
| WikiText, native | −0.00918 | +0.00159 [0.00137, 0.00182] | +0.00002 |
| WikiText, shifted | +0.01222 | −0.00728 [−0.00780, −0.00679] | +0.00026 |
| Senate, native | −0.05791 | +0.00626 [0.00552, 0.00698] | −0.00031 |
| Senate, shifted | −0.02170 | −0.00284 [−0.00410, −0.00156] | −0.00008 |

Relative to the bounded oracle, the fitted source-aware head closes roughly 4% of the gap on native WikiText and 12% on native Senate. The raw training and calibrated repair differ, and the remaining gap may also reflect missing information or inadequate feature geometry. Source-aware authenticity and utility had centered-score cosine ranges of −0.63 to −0.55 on native WikiText and −0.86 to −0.79 on native Senate. Under the shift the source-aware ranges were −0.94 to −0.91 on both. These cosines use actual inventory-centered score vectors, equivalent to comparing coefficients under the centered feature Gram matrix. They describe a six-feature head and give no direct evidence about sparse neural circuits. At the unverified start, the utility direction improves raw native likelihood to first order in every paired seed for both panels. On shifted examples both signs reverse.

![Native and shifted likelihood tradeoffs beside the alignment of the two learned objectives](../../../../docs/demo/media/utility-score-geometry.png)

## Why the objectives can disagree

With the distant probability mass fixed, promoting a correct record takes weight from competing values. Promoting an authentic distractor also takes weight from other values and can reduce the probability of the answer. For example, if the correct record has 20% of the distant read, the derivative associated with its logit is proportional to −0.16. A distractor with the same weight has derivative proportional to +0.04. The positive factor the derivatives share is the total distant probability mass divided by the current probability of the correct byte. Lean verifies the formula, both signs when competitors are present, the cancellation for a shared logit shift, and the monotonicity that makes the full hit-only repair an oracle.

The first Slurm job exited at the hash check because its input named the wrong earlier controller root. The completed run verified the correct registered controller hash and used unchanged code and feature data. All five successful tasks ran on HPG CPU. [Slurm receipts](utility-oracle-receipt.txt) · [Lean proof](ReadUtility.lean) · [Compiler audit](utility-lean-verification.txt) · [Oracle aggregate](oracle.json) · [Likelihood and geometry aggregate](utility-opened.json)

## Reproduction

Use the feature and fit directories of [the paired authenticity study](../REPRODUCTION.md) and the same frozen controller root whose seal is committed by that study. Set PYTHONPATH to the parent study code, use NumPy and SciPy, and run the three stages in order.

```sh
python -B utility_oracle.py "$record" "$prior" "$out/oracle.json"
for seed in 942661 942673 942707; do
  python -B utility_fit.py "$record" "$prior" "$out" "$seed"
done
python -B utility_opened.py "$record" "$prior" "$out"
python -B plot_utility_oracle.py "$out/oracle.json" oracle-headroom.png
python -B plot_utility_geometry.py "$out/utility-opened.json" utility-score-geometry.png
```

The first stage reads only the opened feature manifest and hash-checks the prior seal. The second reads only development inputs and retains exact fit and calibration groups. The third verifies prior and new fit hashes before computing all four opened comparisons. Compile the Lean file against Lean 4.23.0 and Mathlib 4.23.0 with warnings as errors.
