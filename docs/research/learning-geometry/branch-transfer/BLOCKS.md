# What can we attribute to a block?

Start with both query branches switched off. Let a be the loss saved by switching on the first alone, b by switching on the second alone, and t by switching on both. The interaction is t − a − b.

If the first branch gets half of the interaction, its credit is

    a + (t − a − b)/2 = (a + (t − b))/2.

This is the average of its contribution when it enters first and when it enters second. Equal sharing is the unique allocation that adds to t and gives both branches the same adjustment to their single-branch gains. That assumption is a convention. Even if the first branch gets fraction w of the interaction, its credit still lies between a and t−b, because it equals

    (1−w) a + w (t−b).

The sign is strictly positive for every allocation exactly when both endpoints are positive. Negating all three gains gives the corresponding negative test. For example, if the two branches individually save 3 and 2 millinats, but together save only 1, the first gets an average of +1 while its endpoints are +3 and −1. Calling it beneficial without specifying the other branch would hide the reversal.

[Lean proof](Blocks.lean) · [Axiom audit](Blocks.log). The statements concern allocations of loss changes measured with frozen weights. They do not establish what happens if a block is retrained.
