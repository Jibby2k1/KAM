# How much did restoring keys and values each help?

A model reads an altered document. Restore its original keys, original values or both in the same layer at the same positions. Measure loss on the same targets every time. Which restoration gets more credit depends on the order when one component changes how useful the other is.

![Both orders save ten loss units but assign credit differently](example.png)

The chart is a constructed example verified by Lean. The first path gives keys 3 and values 7. The second gives values 2 and keys 8. Both changes help in both orders, yet the apparent winner flips. Averaging the paths gives keys 5.5 and values 4.5.

## What can be proved exactly

Let D, K, V and B be the losses with donor text, keys restored, values restored and both restored. Smaller is better. The individual first-step gains are D−K and D−V. The interaction I = K + V − D − B is the change in either gain when the other component is already restored. Positive I indicates complementarity. The joint gain D−B equals the sum of both first-step gains plus I.

The two-player Shapley rule weights the two possible restoration orders equally. It gives each component its first-step gain plus half of I. The key-minus-value credit gap simplifies to **G = V−K**. Keys lead exactly when the key-only loss is lower than the value-only loss. The two single-order gaps are G−I and G+I.

- When |G| > |I|, both orders favor the same component.
- When |G| < |I|, the orders favor opposite components.
- When |G| = |I|, at least one order ties.

For an unedited loss U, total damage D−U equals the two Shapley credits plus B−U. Report that remainder. The joint intervention can leave other paths altered. Separate layer experiments can have overlapping downstream effects, so adding their gains can double-count them.

## Scope and checks

These statements concern arithmetic on a fixed four-cell table of real losses. They permit negative gains. A weighted average or matched control difference commutes with the credit and interaction calculations when all four cells use the same weights. Pair before computing a contrast. For per-target NLL, average on the loss scale before exponentiating if perplexity is desired. The results establish no particular direction or empirical mechanism, and they give no guarantee that off-distribution patches represent natural model states.

[Restore.lean](Restore.lean) contains 14 checked statements. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 on LEAN_PATH. The script treats warnings as errors and checks the [axiom report](audit.log) for every theorem. Only the standard axioms propext, Classical.choice and Quot.sound appeared. [Figure source](example.py) · [Vector figure](example.svg).
