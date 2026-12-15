# What happens when the model stops getting credit for repeated spaces?

A formatting pattern contributed 66,605 of 614,400 training targets. All occurred in BillSum. We left every token in place and masked the loss on a standalone space following another standalone space. We also removed the same number of losses with a randomized mask matched on totals by window and by position. The mean loss uses the remaining targets, so the intervention also reweights them.

![Perplexity and training tradeoff](spacing.png)

## A small benefit with a large hidden cost

For end-to-end dot attention, abstract perplexity fell from 255.72 to 253.89. Accuracy moved from 8.793% to 8.823%. The randomized mask gave perplexity 257.53. Savings were 7.19 [1.98, 12.43] millinats per target against all targets and 14.22 [7.81, 20.70] against random removal. All six journal means favored targeted removal against the full objective. The paired nonlinear query and the two local training arms showed similar savings. We found no reliable change in the local training penalty.

Kubernetes gave a favorable mean for dot attention, 411.60 to 405.92, but savings of 13.90 [−4.38, 30.34] millinats include zero. No schedule passed the two-panel rule. Both evaluation panels contain zero instances of the removed transition.

Score the entire training stream and the picture changes. Dot loss on the repeated targets rises from 0.104 to 9.165 nats. Per original target that adds 0.9822 nats, dwarfing savings of 0.0447 on everything else. Throwing away that part of the task is costly. [Can we assign it to a specialist?](../run-head/)

## Reading the tables

192 fits across 16 matched starts and 512 updates each. D means dot and O uses a paired orthogonal query transformation. F uses end-to-end loss and LC trains the first block locally with a copied readout and detached boundary. A scores every target, T omits repeats and S is the matched sham. Both losses use the selected mask. All 64 full-objective fits reproduced the reference. Paired bootstrap intervals use 50,000 draws over starts and evaluation groups with a 24-comparison Bonferroni adjustment. See [primary contrasts](gates.csv), [journal sensitivity](journals.csv) and [training decomposition](accounting.csv). These previously examined panels support a mechanism diagnostic only.
