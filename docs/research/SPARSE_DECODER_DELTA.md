# Which decoder changes carry better predictions?

Editing just 16 residual coordinates in the first decoder block lowered
next-token loss on development data. A target-gradient rule chose the
coordinates. The edit beat equally large high-energy and random edits at
the same perturbation norm. On two held-out sources it beat the high-energy
control, with uncertain improvements over random and the unedited model.

| Evaluation | Groups | Gain over unedited | Gain over high energy | Gain over random |
| --- | ---: | ---: | ---: | ---: |
| Selection audit | 64 | +0.00466 [0.00176, 0.00809] | +0.00451 [0.00279, 0.00677] | +0.00456 [0.00235, 0.00749] |
| Development | 128 | +0.00512 [0.00280, 0.00797] | +0.00475 [0.00378, 0.00591] | +0.00463 [0.00301, 0.00685] |
| Congressional reports | 128 | +0.00504 [−0.00307, 0.00999] | +0.00550 [0.00108, 0.00809] | +0.00441 [−0.00225, 0.00812] |
| Federal Register | 32 | +0.00579 [−0.00177, 0.01213] | +0.00594 [0.00102, 0.01037] | +0.00514 [−0.00063, 0.01006] |

Positive gains are reductions in bits per byte. The audit intervals are
simultaneous across four blocks and three contrasts. The selected-block
intervals are simultaneous across three panels and three contrasts.
We reused the three paired training seeds and bootstrapped seeds and
document groups. The two source-held panels were already open in prior
work. Their results measure reuse on those sources.

![Four decoder blocks, with matched intervention effects and first-order predictions](../demo/sparse-decoder-delta.png)

## What the intervention changes

Evaluate each donor block and replay block on the same replay input.
Their difference gives a vector of activation changes at each token.
Using 48 calibration hosts, choose 16 coordinates per block and seed.
The gradient rule prefers changes whose signed product with the target
loss gradient predicts a loss reduction. The energy control prefers
the largest changes by squared norm. The random control samples
coordinates uniformly. For each window, reduce all three norms to the
smallest of the three and leave BOS and padding untouched. The rest of
the replay model, including its output table, stays fixed.

Only the first block cleared the locked audit gate on 64 separate
training hosts. At that block, the patch shared 2–5 coordinates with
the high-energy control across the three seeds. Its mean predicted
first-order gain was 0.00904 bits per byte on the audit data and its
actual gain was 0.00466. The last block had a positive first-order
prediction and a slightly negative observed point effect. The full
first-block delta also increased observed audit loss by 0.01521
bits per byte at 3.61 times the mean sparse patch norm. A dense edit
at the same dose is needed to tell whether sparsity itself matters.

Equalizing edit norms changes the first-order score from a signed
dot product to a signed dot product divided by the edit norm, times
the common dose. Lean verifies the exact ordering rule and gives a
two-coordinate counterexample where equalizing the dose reverses the
raw gradient ranking. The empirical effect localizes a useful
intervention in this checkpoint's coordinates. A rotation control
would test how much that localization depends on the basis.
[Lean source](SparsePatchDose.lean) · [Axiom audit](SparsePatchDose.audit)

HiPerGator job 55056863 completed on one university RTX PRO 6000.
An independent NumPy replay reproduced all 21 paired intervals and
checked equality of the sparse-arm doses in the grouped receipts.
The two reserved rank-matched head swaps remain untouched.
[Aggregate measurements](sparse-decoder-delta-aggregate.json)
