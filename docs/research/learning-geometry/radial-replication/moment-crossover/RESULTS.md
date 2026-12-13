# An unmatched Adam state makes the first step extreme

We started at the same trained weights and held Adam’s counter at 512. Keeping only the gradient average produced an adaptive step 311–353 times the larger of the two matched control steps in all 48 cases. Keeping only the average of squared gradients produced ratios of 0.218–0.235 and no exceedances. The registered limit was ten. This blocks any claim that one average matters more under ordinary training.

![Order sensitivity and average loss across four states](moments.png)

## Why the comparison broke down

Suppose one coordinate had a nonzero gradient average but the current gradient is zero. If we clear the squared-gradient average, the denominator in Adam’s next update falls to epsilon while the numerator retains 90% of its earlier value. The numerator and denominator normally develop together. The artificial combination can change both direction and length at once. This example illustrates a possibility. We did not isolate the cause coordinate by coordinate. The recorded ratios exclude weight decay. The audit checked stored norms and their ratios. It could not reconstruct every optimizer tensor.

## Stability and loss can move in opposite directions

Keeping only squared gradients instead of clearing both reduced the discrepancy between orders of training batches in centered head suppression effects, sorted independently within each report from 2.156 to 1.731 RMS millinats for dot and 2.210 to 1.844 for radial. Yet mean loss increased by 2.91 [2.48, 3.34] and 2.83 [2.41, 3.21] millinats per target. Keeping both compared with clearing both reduced head sensitivity while the corresponding mean loss difference was uncertain. This comparison holds the clock fixed. Earlier complete resets changed the clock as well.

Each of 12 paired starts and two scorers saw two orders of 128 identical batches, then 384 common updates. The 1,024 PNNL reports were previously examined. We adjusted 72 comparisons over 50,000 paired draws of starts and reports. These 12 new jobs used 1,254 L4 seconds.

[All comparisons](tests.csv) · [Decisions](decision.log) · [Independent checks](independent.log)
