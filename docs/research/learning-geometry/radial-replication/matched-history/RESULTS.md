# Adam’s two averages work together at matched step lengths

**Keeping both averages gave the lowest mean loss on this panel.** The effect of keeping the gradient average changed sign depending on whether its squared-gradient counterpart was present. The primary test of attention-head stability remained unresolved for both scorers.

![Adjusted contrasts for head sensitivity and mean prediction loss](norm.png)

## The interaction

Adam remembers a running average of gradients and a running average of squared gradients. The first contributes a direction. The second rescales coordinates. After 512 common updates we independently cleared or retained each average without changing the model weights or Adam’s step counter. Each of two shuffles used the same 128 intact batches. We matched each adaptive step’s global length to the intact-history trajectory for that scorer, start and order. All arms then ran another 384 common batches with standard AdamW. Weight decay stayed separate.

| History retained | Dot mean NLL | Radial mean NLL | Dot head sensitivity | Radial head sensitivity |
|---|---:|---:|---:|---:|
| Neither | 5.01365 | 5.00691 | 1.797 | 1.876 |
| Squared gradients only | 5.01266 | 5.00585 | 1.802 | 1.881 |
| Gradients only | 5.01941 | 5.01257 | 1.879 | 1.978 |
| Both | 5.01015 | 5.00325 | 1.760 | 1.860 |

Mean NLL is calibrated negative log likelihood in nats per target, averaged over training orders. Head sensitivity is the root mean square change in centered, sorted head suppression costs between orders in millinats. Lower values are preferable on each measure.

- With squared gradients retained, keeping the gradient average **saved** 2.52 [2.23, 2.79] millinats per target for dot and 2.59 [2.24, 2.89] for radial.
- With squared gradients cleared, keeping the gradient average **cost** 5.76 [4.67, 6.98] and 5.66 [4.68, 6.68], respectively.
- The difference between those savings, cleared minus retained, was −8.28 [−9.56, −7.07] and −8.26 [−9.46, −7.04]. Both signs held at all 12 starts.
- Keeping both instead of clearing both saved 3.51 [3.13, 3.88] and 3.66 [3.33, 4.04] millinats per target. Keeping only the gradient average still cost 9.27 [8.03, 10.65] and 9.32 [8.16, 10.57] relative to keeping both.

## What remained unresolved

For each report we measured the NLL cost of restricting each second-layer head to its three most recent keys. Centering removes the mean across heads. Sorting allows the heads to exchange identities. Our primary test uses the mean squared difference between the two resulting three-entry profiles.

Keeping both instead of clearing both reduced that squared discrepancy by an estimated 0.129 [−0.034, 0.370] millinats² for dot and 0.058 [−0.248, 0.343] for radial. The intervals cross zero. The registered rule therefore gives no component dominance claim for stability. The difference in squared clean losses between orders also remained unresolved for this contrast. The mean prediction result answers a different question.

The [paired study](paired.csv) shows why this distinction matters. Matching the gradient-only arm cut its extreme squared head sensitivity by about 99% versus the unmatched version. It also changed gradients throughout training. The remaining prediction cost cannot be attributed to one direction, one step, or a universal defect in gradient memory.

## Verification and scope

The maximum relative error in realized adaptive length against its analytic target was 5.35 × 10⁻⁷. The largest adaptive length ratio to intact history in the following 384 steps was 1.0091 or less, below the 10× guard. The 12 paired jobs consumed 2,208 L4 seconds and reproduced the original intact-history trajectory, including 512 continuation rows, calibration, clean scores and head edits. An [independent CPU audit](independent.log) checked 98,304 logged steps and all 72 contrasts. The archived scalar summaries do not recover the full optimizer vectors.

Intervals use 50,000 paired Cartesian draws over 12 starts and 1,024 PNNL reports, with .025/72 per tail. The two orders and opened panel limit generalization. The intervention matches global adaptive lengths within each order. Individual layers, total displacement including decay, future gradients and post-release lengths can differ. The result supports retaining ordinary AdamW as the comparison baseline. It does not establish a radial architecture advantage or a better pretraining recipe.



The experiment used the previously examined PNNL panel. In the [paired comparison](paired.csv), the two digits indicate retention of the first and second moments respectively. See the [adjusted tests](tests.csv).

![How matching changes sensitivity](lengths.png)
