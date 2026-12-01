# Repetition at fixed modular-pair coverage

This generated CPU study asks whether changing exposure to already observed training pairs can produce a late acquisition benefit without changing the training roster. It follows the modular pair-coverage experiment, where input-pair identity and repetition changed together.

All 12 fits use the same 396 unordered pairs for addition modulo 31. A disjoint common development set and a disjoint common final set each have 50 pairs. The evaluation memberships avoid all earlier p31 development and final memberships recovered from the public split seed recipes. They may include pairs used to train earlier fits. The new fits use only their own training complement. Earlier fitted models and outcomes are outside this comparison.

The balanced condition shuffles cycles over all 764 ordered training rows. The skewed condition preserves the complete first cycle and then redirects three of every four visits to each of 49 preassigned rare off-diagonal pairs. Each redirected visit uses a common row of exactly the same answer and operand orientation. Every training pair appears in both conditions, and both conditions preserve the full ordered label sequence and positions in each batch. Across all three paired seeds the changes affected about 9.62% of events at the late endpoint. Balanced exposure was 4,117–4,118 visits per ordered row. Skewed exposure was 1,030–1,031 for rare rows and 4,117–5,148 for common rows. The count-only inverse concentration measure `(sum(count))^2 / sum(count^2)` fell from 764.0 to 704.1–704.4 effective ordered rows, at the same literal support of 764.

The routed-bank model K1 and the widened dot-attention model T1 have 15,457 and 15,424 trainable parameters and match initial outputs. The two modes within an arm use the same model shape and optimizer recipe. The two fixed scoring ages represent 786,432 and 3,145,728 training targets. The final scoring seal binds every fit and checkpoint before opening its common final rows. Strict accuracy requires all existing orders of a pair to be correct. NLL averages first across existing orders and then across pairs.

## Results

Changes are skewed minus balanced. Crossed percentile intervals use 4,000 draws of the three paired fit seeds and 50 final groups, with one common group resample across the drawn seeds. They describe one generated split and give no experiment-wide multiplicity correction or across-split inference.

| Arm and updates | Strict accuracy change (pp) | Equal-group NLL change (nats) |
| --- | ---: | ---: |
| K1, 6,144 | +16.67 [−66.00, +100.00] | −2.826 [−12.014, +4.772] |
| T1, 6,144 | +31.33 [−52.00, +100.00] | −2.810 [−8.843, +3.781] |
| K1, 24,576 | +28.00 [−19.33, +96.00] | −2.638 [−8.242, +0.911] |
| T1, 24,576 | +4.67 [−6.67, +18.00] | −0.116 [−0.858, +0.681] |

The late gate required at least +5 pp, positive effects in two or more paired seeds, and a strictly positive lower crossed interval in both arms. Each arm had two positive paired effects, but neither interval met the gate and the T1 mean was below +5 pp. K1 paired effects were +98, −20 and +6 pp. T1 paired effects were +2, −6 and +18 pp. Both age-interaction intervals included zero. All fitted models classified all 396 fit groups correctly at the late endpoint. Repetition changed individual generalization trajectories at the same literal coverage. These three paired seeds leave a consistent late benefit and the explanation of the earlier coverage reversal unresolved.

| Paired seed | Mode | Arm | Development correct out of 50 | Final correct out of 50 |
| --- | --- | --- | --- | --- |
| 116627 | Balanced | T1 | 2, 1, 0, 3, 49, 48 | 0, 49 |
| 116627 | Balanced | K1 | 2, 1, 0, 0, 0, 3 | 0, 1 |
| 116627 | Skewed | T1 | 2, 25, 48, 50, 50, 50 | 50, 50 |
| 116627 | Skewed | K1 | 2, 40, 50, 49, 49, 50 | 50, 50 |
| 116639 | Balanced | T1 | 0, 41, 50, 50, 50, 50 | 49, 50 |
| 116639 | Balanced | K1 | 0, 27, 49, 50, 50, 50 | 50, 50 |
| 116639 | Skewed | T1 | 0, 15, 18, 24, 40, 47 | 22, 47 |
| 116639 | Skewed | K1 | 0, 11, 12, 20, 25, 36 | 16, 40 |
| 116651 | Balanced | T1 | 1, 6, 10, 23, 41, 40 | 26, 41 |
| 116651 | Balanced | K1 | 1, 0, 7, 37, 46, 48 | 41, 47 |
| 116651 | Skewed | T1 | 1, 24, 50, 50, 48, 50 | 50, 50 |
| 116651 | Skewed | K1 | 1, 5, 50, 50, 50, 50 | 50, 50 |

Development ages were 0, 1,024, 4,096, 6,144, 12,288 and 24,576. Final ages were 6,144 and 24,576. Fit receipts provide scalar loss and accuracy at all listed ages. There was no validation selection or Fourier intervention.

## Verify and replay

Run `python3 -B verify_public.py` from this directory to verify the public seal chain, 24 endpoint scalars, 24 point-estimate coordinates and decision. The original replay separately recomputed per-group statistics from every checkpoint, rebuilt all 24 interval coordinates and checked the exact 9,437,184 paired label-and-orientation matches. This package contains scalar receipts and SHA-256 commitments. Checkpoints, case-level metrics and logs remain outside the package.

On an environment with Python 3.11, NumPy and Torch 2.10.0, use the repository with the source pins in `protocol.json`. The original run used deterministic ARM64 CPU, two CPU threads per fit and at most two fits at once. The 12 fits took 24.3–35.1 seconds per fit with scheduled diagnostics, with a 31.2-second median. Numerical equality of independently regenerated training results across hardware and library builds is unverified. Run from this directory and choose a new scratch path.

```sh
repository=$(git rev-parse --show-toplevel)
work=/path/to/new/fixed-roster-repetition-work
python3.11 -B repetition_fit.py --repo "$repository" --work "$work" freeze
cp score-source-lock.json "$work/score-source-lock.json"
python3.11 -B repetition_batch.py --repo "$repository" --work "$work"
python3.11 -B repetition_score.py --repo "$repository" --work "$work" seal
python3.11 -B repetition_score.py --repo "$repository" --work "$work" evaluate
python3.11 -B repetition_score.py --repo "$repository" --work "$work" verify
```
