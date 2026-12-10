# Where does the final aligned embedding gain reside?

We replayed the aligned, random and shuffled compact embedding models after
2,048 updates. For each frozen checkpoint we independently retained or
removed the learned input and output corrections, while preserving its
trained shared table and all other weights. Each correction is rank four.
Every replay predicts the same tokens on the same six previously opened
sources. Comparisons pair the three training seeds and resample source groups.

The input correction changes the representation each token supplies to the
decoder. The output correction changes how the final representation scores
candidate next tokens. To account for a possible interaction, measure the
gain from restoring each correction twice, once with its partner present
and once with its partner absent. Use the mean as that correction's credit.

For example, suppose losses with neither, input only, output only and both
are 10, 8, 9 and 6. Restoring input saves 2 units without output and 3 with
it, for input credit 2.5. Restoring output saves 1 without input and 2 with
it, for output credit 1.5. Together they account for the full improvement of
4 units. The native gap between two checkpoints equals the gap with both
corrections removed plus the two differences in credit. Lean checks this
identity, uniqueness under equal sharing of the interaction, and the sign
of the interaction. [Lean source](EmbeddingChannelCredit.lean) · [Axiom audit](EmbeddingChannelCredit.audit)

The replay checks whether the stored corrections are needed by the already
trained network. Shared weights can learn to use the corrections and can
also adapt in ways that persist after their removal. This design leaves
the effect of retraining without a correction as a separate question.

## Prediction gains on encyclopedia text

| Comparison | Native gain | Gain with both paths removed | Extra input credit | Extra output credit |
| --- | ---: | ---: | ---: | ---: |
| Aligned vs. random | +0.07187 [+0.01244, +0.26990] | −0.18757 [−0.32936, +0.06646] | +0.04942 [−0.14778, +0.17605] | +0.21002 [+0.17684, +0.26678] |
| Aligned vs. shuffled | +0.08371 [+0.02275, +0.25640] | −0.25323 [−0.47946, −0.08323] | +0.18139 [+0.02887, +0.32241] | +0.15555 [+0.00397, +0.27335] |

Values are bits per scored byte, with positive values favoring alignment.
The trained shared weights by themselves have higher prediction loss in
the aligned model in both point comparisons, with a resolved disadvantage
against the shuffled basis. Restoring the learned corrections changes the
ranking. Across all targets the output credit favors alignment over both
controls. For the first target token at each supplied-prefix boundary,
the input credit favors alignment over both controls. Within the aligned model,
input and output credit across all targets are 0.780 and 0.225 bits per
byte respectively. The table measures the differences in those credits
between models. The first-token
differences are +0.21762 [0.00478, 0.41068] and +0.31797
[0.16250, 0.47581] bits per first-target byte. That slice contains 506
bytes. The 65,026 bytes from later targets dominate the full result. The
difference between slices may reflect which tokens they contain, as well
as which representations they can access.

Across all six sources, the output credit favors alignment over random
initialization, and the input credit favors alignment over the shuffled
basis. Against the alternative control each pattern is more mixed. The
native book comparison still misses its independent gate.

![Native advantage split into the gain from shared parameters and the input and output differences](../demo/aligned-embedding-channels.png)

Fast replays exactly reproduced direct zeroing on the 48 fit calibration
hosts. The native scores matched the archived group sums within the locked
tolerance. HPG job 55035536 completed on a university-wide RTX6000 GPU.
The local NumPy calculation reproduced all 180 paired simultaneous
intervals. The full-continuation units are bits per byte. First and later
slices are normalized by their respective scored bytes. [Aggregate scores](aligned-embedding-channels-aggregate.json)
