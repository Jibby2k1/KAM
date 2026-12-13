# Step length changes which source benefits

Start from the same edited weights and optimizer memory. In one copy let Adam choose each later step length. In the other copy rescale each adaptive update to match the ordinary training path. The copies see identical batches. After 31 updates the choice of lengths improved prediction on project descriptions and worsened prediction on software manuals.

![Within-source effects and their paired difference](source.png)

|Edited lengths versus ordinary lengths with edited memory|Dot|Radial|
|---|---:|---:|
|Manuals|−27.00 [−43.46, −12.59]|−28.63 [−44.38, −14.94]|
|Projects|110.69 [100.50, 120.81]|110.53 [101.11, 119.77]|
|Projects minus manuals|137.69 [120.69, 155.49]|139.16 [122.50, 156.25]|

All entries are millinats saved per token. The primary source interaction passed for loss and log rank. On manuals, log rank and top-one accuracy improved while loss worsened. Even when we matched ordinary step lengths, keeping the edited weights and history still cost 45.41 and 45.67 millinats against ordinary training on manuals. Step length alone cannot account for that cost.

## Can ordinary Adam use the same lengths?

When we copied the edited lengths into ordinary optimizer memory after the shared first edit, the resulting model beat unedited training by 116.78 and 118.08 millinats on projects. On manuals the corresponding savings were −8.92 [−22.86, 3.78] and −9.89 [−23.48, 3.02]. Only projects passed the improvement and recovery rules. The copied sequence requires a second training trajectory. Later gradients change when step lengths change, so this measures a policy intervention over time.

## Scope and correction

The frozen protocol omitted ACL in the description of training. The tensor matches the source ledger byte for byte. It holds 1,024 ACL, 1,536 Reuters and 1,536 BillSum windows. This is a documentation correction. No training or scoring data changed.

These are the same previously examined 256 manuals and 256 project descriptions, each with 150 next-piece targets. We averaged three edit times per fit and paired six starts and four orders. Intervals use 100,000 crossed resamples over starts, orders and works or 133 project calls, adjusted over 216 comparisons. Shared organizations and the small number of fits limit coverage. The independent audit verified 48 trajectories, 192 scores, 5,184 paired effects and all [216 tests](source.csv) from 24 jobs using 2,121 L4 seconds. No general superiority of either scorer follows.
