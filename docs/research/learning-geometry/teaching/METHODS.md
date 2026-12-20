# What did we change, and what stayed fixed?

[Results](README.md) · [Earlier protocol](../error-neighbors/METHODS.md) · [Proofs](proof/)

## Forecast experiments

Use the six ordinary dot readers trained for 216 updates, seeds 7311–7316. Keep the 2,046-token vocabulary, supplied segmentation and the full prefix in the forecast. Three suggestions from distinct hosts in a separate bank of 644 Web hosts share the last two tokens with the query. Repeated suggestions count once for membership. M1 mixes neural and vote probabilities with a learned weight. HALF averages M1 and the earlier logit correction based on vote frequency. [Background](../votes/).

The original Web split has 192 hosts for fitting, 64 for calibration and 128 for evaluation. The four technical sites cover 405 calendar dates. Scores cover 32,768 Web bytes and 102,720 technical bytes. Use bits per byte and the exponential of average token loss in nats, averaging sites equally in technical text. Gains in the CSVs are **bits per byte**, multiplied by 1,000 in the article. Positive saves loss. Ineligible rows use the unassisted forecast in all arms. These previously examined panels cannot establish a result on fresh publishers.

**Edit.** Let H indicate that a suggestion is correct and q be the total probability M1 gives the set. Add h to its log odds while keeping the proportions within and outside the set. With q′ the edited probability, the exact log-loss saving in nats is

$$Hh-\log(1-q+q\exp h)=(H-q)h-D_{\rm KL}(\mathrm{Bern}(q)\Vert\mathrm{Bern}(q')).$$

Fit a logistic regression with the original log odds as offset. Use mean loss, ridge 0.002 excluding intercept, fit-only standardization with a 0.02 floor and clipping at four standard deviations. L contains the [13 earlier cues](../error-neighbors/METHODS.md) and original log odds. G adds frequency features. I and J add a last-token or token-pair offset, penalized by half the sum of squared offsets on the total-loss scale. Unseen offsets are zero. E, B and F add 48 coordinates of the embedding, two-token state and full state respectively to L. Suffix 0 means initialization. Prefix U indicates unrestricted controls matched to the blocked fitting row count within each host.

**Identity exclusion.** Sort the bank keys by descending frequency of the latest token, breaking ties by ID. Assign round-robin to four folds. Block either last tokens or whole ordered pairs. Fit on three folds and score the fourth, rotating through all four. The base model and the memory can know these identities. Only the supplementary classifier excludes them. A token may still occur elsewhere in a prefix. Compare at unit edit strength, reporting half strength as a sensitivity. Split the signed term into between- and within-identity contributions separately for each start with the site and byte weights. The uniform shuffle proof assumes equal row weights. The weighted decomposition holds without that assumption.

**Component swaps.** With latest-token blocking, the first bit selects the trained token table, the second the rest of the trained reader including position, both blocks and normalization. Zeros choose initial weights. Keep the forecast fixed and refit the supplementary classifier for each provider. Use the last two tokens at original positions or the last one alone (One). For 00w and 11w apply an invertible, regularized inverse square root of the fit covariance after standardization and clipping, with eigenvalue floor 0.01 times the mean eigenvalue. Restore total variance. A linear classifier can transport its coefficients across this change, though its ridge penalty changes. Effective dimension is exp of Shannon entropy of normalized covariance eigenvalues. This summary describes variance, independently of the labels.

Report unit strength and a separate nested analysis. For each start, outer fold and arm, fit on two of the three remaining identity folds using fitting hosts and evaluate on the third using dev hosts. Pool the three rotations. Choose the multiplier in {0, 0.25, 0.5, 1, 2} with greatest mean saving, preferring the smaller on ties. Refit on all allowed folds, then apply that multiplier. No evaluation targets enter selection.

**Uncertainty.** Average starts first. For each 48-comparison study use 60,000 paired bootstrap draws per panel. Resample hosts or calendar dates, sharing date weights across sites. Also cross those draws with resampling identities within each fold, renormalizing the active composition within each site to the source-only coverage. Pair blocking also checks latest-token resampling. Take the envelope of intervals with tail probability 0.025/48. Require mean saving ≥0.001 bits per byte, a positive lower endpoint, five of six positive starts and positive results after every single source or identity deletion. Apply the symmetric rule for harm. Intervals condition on fits, bank, starts and folds. A repeat of 480,000 crossed draws for technical F vs F0 yielded [0.030, 8.544] bits per 1,000 bytes. One of eight batches crossed zero.

An inference change required beating the adaptive forecast, blend and frequency control on both families with nested selection. A component attribution required both the average effect and the effect with the other part trained on both families. Neither rule passed. [Coverage](blocked/support.csv) · [Block sensitivity](blocked/sensitivity.csv) · [Swap sensitivity](parts/uncertainty.csv)

## Local update experiment

Independently fit a state-based hit classifier with two-token offsets on 192 training hosts. Take two disjoint sets of 64 update and 96 diagnostic hosts. Each host provides 256 bytes. The original reader could have trained on all 512 hosts. Diagnostic inputs contain 16,312 targets. There is no inference-time memory in these scores.

Use dot and projected hinge at 64 and 216 updates over the six starts. Let u be the ordinary unit loss gradient on update hosts, v the unit component of the auxiliary gradient perpendicular to u and d the gradient on diagnostic hosts. Subtract 0.05 times u or its rotation cu + 0.1cv, with c = 1/√1.01. Relative first-order saving is

$$0.05\,[0.1c\langle d,v\rangle-(1-c)\langle d,u\rangle].$$

Compare against ordinary training, rotating with within-key shuffled labels, and rotating with empirical hit fractions per key. Shuffling only changed 56/1,440 and 72/1,428 labels. The classifier is fixed, so shams can retain signal. Use 60,000 paired whole-host draws within diagnostic groups with tail probability 0.025/12. Require a positive lower endpoint, both role means positive, at least five positive starts, all single deletions positive and a positive mean first-order effect. All three comparisons must pass for both readers and both checkpoints. These measurements condition on the specific update batches. They do not forecast a full optimizer trajectory.

## Reproduce the aggregate checks

Run from this directory with Python 3. The script checks arithmetic, reported decisions and both plots. No individual text, checkpoints or per-source predictions are included. Recomputing the fits and intervals requires those inputs.

```sh
python3 -B verify.py
cd proof
python3 -B example.py
PC80=../../votes/moments PC95=../../error-neighbors/proof bash proof.sh
```

See [the proof notes](proof/) for the Lean 4.23.0 and Mathlib requirements.
