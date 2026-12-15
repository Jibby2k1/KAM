# What can the exposure comparison isolate?

Two models A and B share most training data. A saw passage x and B saw its match y. Both are evaluated on both passages with and without an extra query branch. Define a benefit as the increase in loss when the branch is removed. A positive benefit means the branch helped.

| Benefit | Passage x | Passage y |
|---|---:|---:|
| Model A | a | b |
| Model B | c | d |

The mean benefit on seen passages is (a+d)/2. The unseen mean is (b+c)/2. Subtracting leaves the interaction

    Δ = (a + d − b − c)/2.

This cancels any additive contribution shared by a whole row or column. For instance, suppose A always benefits 5 millinats more than B, and passage x always benefits 3 more than y. The table (8,5,3,0) yields zero. Now add 2 only to the two seen entries. The table (10,5,3,2) yields 2. Averages without the crossing can mix these effects.

## Is there another invariant comparison?

Suppose a statistic is unchanged by adding arbitrary row and column offsets, and reads t/2 on a table with only its bottom-right entry t. Subtract a from the first row, c from the second and add a−b to the second column. Only the bottom-right entry remains, with value a+d−b−c. Therefore the statistic must equal Δ. The normalization matters. Invariance alone also allows nonlinear functions of Δ.

## What if a larger gap signals worse generalization?

Write the exposure gap in a loss as mean unseen loss minus mean seen loss. Then

    Δ = native exposure gap − exposure gap with the branch removed.

So a positive value can come from more benefit on seen passages, more damage on unseen passages, or both. Whether a branch improves predictions over a separately trained dot model is a different comparison. The intervention restores the same trained backbone in both conditions. The full training sets differ in 512 matched slots at once. This design cannot assign a causal effect to a single training example.

[Five Lean statements](Exposure.lean) verify cancellation, uniqueness under the specified normalization, the exposure-gap identity, the sign criterion and reversal under exchange. [Axiom audit](Exposure.log) uses Lean and Mathlib 4.23.0 with warnings fatal. These algebraic identities apply to real scores. They do not establish a statistical effect or the correctness of the training implementation.
