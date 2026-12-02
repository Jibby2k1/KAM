# E073 · Crossed-cue prediction from strictly earlier history

For finite weighted worlds, let the observed information contain an arbitrary permitted history, crossed cues and any side information that stays fixed under a pairing. The predictor can apply any fitted or adaptive function to this information. Suppose the pairing preserves each world's weight and observed information, and reverses the true sign while preserving its amplitude. On every positive-mass information class, Lean verifies

$$
\mathbb{E}\big[(Y-p)^2\mid I=i\big]
=
\mathbb{E}\big[A^2\mid I=i\big]+p(i)^2.
$$

The weighted signal mean is exactly zero in the same class. If the amplitude is known from the information, the first term is simply $A(i)^2$. Zero is the unique optimal scalar prediction within that class, even when a strict-prefix computation recovers the amplitude exactly. The general theorem also shows unconditional optimality for nonnegative finite weights and allows hidden amplitude variation. The pairing supplies a concrete sufficient condition for conditional sign balance, with normalization within each positive-mass class.

A four-bit construction keeps the full earlier history and current raw bit 1 fixed. Toggling current bits 2 and 4 preserves both crossed products and reverses both original products. The familiar crossed-product amplitude relation is established in [E071](../crossed_cue_control_lean/README.md). This theorem lifts that fixed-cue geometry to arbitrary finite permitted histories and weighted classes. The paired worlds must preserve the history, chosen controls, applicable weights and other admitted side information. The E320 encoder receives all four raw bits and may learn the true sign. The theorem applies to its crossed-information restriction only when a fitted predictor satisfies the invariance condition.

For the leakage witness, the current response is equally likely to be −2 or +2. A predictor using constant prior history has risk $4+p^2$. Adding this current response to visible information breaks the pairing premise. The exact readout of that response has risk zero. This witness uses noiseless finite values to demonstrate the effect of the information boundary.

## Replay

Lean 4.23.0 and Mathlib v4.23.0 compile 21 named statements with warnings treated as errors. The standard axiom audit contains no admitted proofs. The independent rational fixture checks 256 conditional risk decompositions across 32 positive-mass history/cue classes with heterogeneous weights, four predictor maps and both known and varying latent amplitudes. Eight unconditional risk decompositions and the exact leakage witness also pass.

```sh
./check.sh /path/to/built-mathlib /path/to/lean python3
```

The replay compiles only locally and needs an existing built Mathlib checkout. No original experiment data, model outputs, weights or cluster access enter this proof.
