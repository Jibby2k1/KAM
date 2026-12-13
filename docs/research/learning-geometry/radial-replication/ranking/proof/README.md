# What log loss can tell us about token ranking

At a scored position, let **r** be the one-based rank of the true token, breaking equal scores in favor of smaller token IDs. Let **p** be its softmax probability. Every one of the first **r** tokens receives at least **p**, so **rp ≤ 1**. This gives an exact split in nats.

**−log p = log r + log(1 / (rp))**

The second term is nonnegative. A target in tenth place pays at least log 10 nats however its confidence changes while preserving order. Conversely a loss strictly below log 10 guarantees a top-nine prediction.

Any strictly increasing transformation of the logits preserves the full order, including score ties. This includes multiplication by a positive inverse temperature and a common shift. Every loss change under such a transformation comes from the second term. Across training checkpoints either term can change. Average the two terms separately over the same positions and with the same weights as log loss. Taking the logarithm of mean rank gives a different statistic.

The second term measures slack above a target-specific lower bound. It may reflect both score spacing and probability allocated to other tokens. It is not a population calibration metric. A single global temperature need not eliminate it. Better true-token rank can arise from many causes, so retrieval requires separate interventions.

[Lean source](Rank.lean) · [Compiler and axiom audit](audit.log)

The proof assumes a finite linearly ordered vocabulary, real scores and an observed target in that vocabulary. Floating-point ties and underflow must be checked in the evaluation code. Run `lake env lean -DwarningAsError=true /absolute/path/to/Rank.lean` in a Lean 4.23.0 project with Mathlib v4.23.0. The source prints dependencies for each theorem. All eleven use only propext, Classical.choice and Quot.sound.
