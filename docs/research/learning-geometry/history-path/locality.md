# How much history can reach a prediction?

At a fixed input position i, define radius r to mean that the output is unchanged whenever two inputs agree from max(0, i − r) through i. Position indices start at zero. The current ID counts toward the number of visible IDs, so radius zero means one token.

## Worked example

Give each of two attention layers a sliding window of four IDs including the current position. The last layer at position 20 can read positions 17–20. Those states can collectively read positions 14–20. With four more positions of local preprocessing, position 10 is the earliest input allowed by this general bound. This is eleven input IDs. A strict four-ID suffix instead makes only positions 17–20 available at every stage.

| Computation | Maximum number of visible IDs at i, also capped by i+1 |
|---|---:|
| Pointwise preprocessing and two diagonal layers | 1 |
| Preprocessing radius p, two layers of width w ≥ 1 | p + 2(w − 1) + 1 |
| Preprocessing radius four | 2w + 3 |
| Preprocessing radius one from position 8 onward, i ≥ 8 + 2(w − 1) | 2w |
| Recompute all inputs and states from a strict suffix of L ≥ 1 IDs | L |

For the four-wide example the late-position condition holds. The last row before strict recomputation sharpens eleven to eight for this particular flag path.

## What is proved?

[History.lean](History.lean) treats a layer as a function on indexed sequences, allowing absolute position dependence. Composition adds radii because reaching back r through an operation that can already see s previous positions yields at most r + s earlier positions. The bound is sharp for the class of unrestricted local functions. Three delays can relay a token from exactly the farthest allowed distance. Nothing forces a trained attention model to implement delays.

For a strict suffix, fill every position outside it with a fixed symbol and compute from that clipped input. Equal suffixes at the same index then give identical outputs for any deterministic computation on the clipped input. This includes computations that select the visible range by index and recompute its features from scratch. The separate recovery lemma guarantees equality to the original function when its entire receptive field is preserved and the same function runs on both inputs. It does not establish equality for a changed boundary convention.

## Application and limits

For the implementation under study, a width-w triangular attention mask excludes distances w and larger, so each layer has radius w − 1 assuming finite values, standard masked softmax and positionwise normalization and feedforward operations. The local embedding includes at most the previous ID because its span is twice a Boolean. The flag checks up to four previous IDs. It counts a contiguous active run of length n ≤ 4 and activates for n > 0 and 2n ≤ i. At i ≥ 8 the second condition is automatic. The run is positive precisely when the current end flag and immediately previous inner flag hold. From there preprocessing uses at most one prior ID. The late bound assumes this reduced radius at every relevant preprocessing index.

The flag added after the first layer can be carried as a separate channel through that layer. The final normalization, head and a fixed vocabulary projection act at each position independently. To isolate the current token, remove the neighboring embedding and history flag as well as earlier attention edges.

These claims concern the extra score vector before protection. Prefix membership has no uniform finite radius over arbitrary sequence lengths. A distant occurrence can change whether a token is eligible. The full base distribution and protected normalizer may also carry history. Equal pointwise edits can therefore lead to different final predictions.

Lean establishes the abstract implications and the flag inequality. The correspondence with model code, numerical execution and observed gains remain separate checks. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. The [audit](audit.log) checks all twelve declarations in order with warnings treated as errors and allows only the standard axioms propext, Classical.choice and Quot.sound.
