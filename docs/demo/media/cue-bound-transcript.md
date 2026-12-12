# What is a clue worth?

Silent animation · 32 seconds · Exact two-word example

Blue marks the score curve, a gold square tracks the baseline, and a green diamond tracks the reader.

**00:00**  A and B are equally likely. A fair coin picks a sign independently.

**00:04**  Either sign leaves the chance of A at 50%. The clue tells us nothing.

**00:08**  The gate can assign A any probability from 18% to 82%. Higher scores are better.

**00:12**  Give A a 50% chance for both signs. The reader can ignore the clue.

**00:16**  That one correction saves 0.08718 nats per word in expected log loss.

**00:20**  Now let the baseline make the same correction without seeing the sign.

**00:25**  At 50%, the tangent is flat. Neither direction improves the score.

**00:28**  A score gain alone cannot tell us how much information a clue carries.

For a forecast q of A, the expected log score is ½ ln(q) + ½ ln(1 − q). The reader moves from 30% to 50% for either sign. The gain over the original baseline is ½ ln(25/21) ≈ 0.08718 nats per word. Once the baseline also predicts 50%, both forecasts coincide at the peak. Mutual information stays at zero throughout.
