# The step lengths carried the gain on the development panel

We copied the 31 adaptive step lengths produced by a model with edited Adam memory into a second copy starting at the same edited weights with ordinary memory. Each recipient still chose its own update direction. This comparison accounts for a change in future gradients induced by changing earlier movement.

![Development loss under two memories and three length rules](transplant.png)

|Savings from copying lengths with ordinary memory|Dot|Radial|
|---|---:|---:|
|Against ordinary training from the start|78.70 [59.51, 91.07]|81.04 [67.42, 91.81]|
|Against letting ordinary memory choose lengths after the edit|81.00 [61.54, 93.82]|82.27 [69.14, 92.87]|
|Against keeping edited memory at the same copied lengths|35.29 [24.21, 44.10]|36.51 [28.22, 43.41]|

Savings are millinats per target. The sufficiency and recovery tests passed for both scorers, including the one-millinat tolerance. We found no shared evidence that the length benefit was larger under edited history. The original schedule and one fixed shuffle were unresolved against each other. Their equivalence remains unproven.

The donor required another training trajectory. The shuffled schedule can use future lengths. This is a causal diagnostic under a fixed schedule intervention. It cannot show that an online rule can reproduce the benefit, that the initial downhill direction was better, or that a new source benefits.

Six starts crossed with four orders, three edit times, 32 previously examined Reuters and BillSum development windows and eight prefix lengths. Intervals use 100,000 paired draws adjusted across 24 contrasts. The audit verified 48 receipts, 288 shams and 55,296 trajectory rows. The 24 L4 jobs used 1,839 GPU seconds. [All comparisons](transplant.csv)
