# The late write divergence lies almost entirely outside the answer direction

On 148 unlinked 2Wiki question families, **0.02375% [0.02113%, 0.02662%]** of the squared SiLU–linear write difference at update 256 lies along Llama’s A/B output direction after averaging each question’s two option orders. The other **99.97625%** lies in the orthogonal residual. A uniformly random direction in 4,096 dimensions has expected share **0.02441%**. This reference is a scale comparison, with no claim that the model’s updates are isotropic. [Prospective analysis](PROTOCOL.md) · [Exact aggregate](readout-geometry.safe.json)

![Readout-aligned write energy, preservation of the between-arm agreement curves after answer-axis removal, and finite connectivity on held question profiles](../../../docs/demo/media/terminal-readout-geometry.png)

## What the answer sees

After the last adapter adds a write, the model normalizes the residual and scores the two option tokens. The numerator of the real-valued score difference reads a single projection, where the direction is the difference of the two output weight rows multiplied coordinatewise by the frozen RMSNorm weights. Normalize this direction to unit length and call it u. For a write difference δ,

> ‖δ‖² = ⟨u, δ⟩² + ‖δ − ⟨u, δ⟩u‖².

The first term contributes to the A/B numerator. The second can still change the RMS denominator and affect logits for other tokens. The proof checks the squared-energy partition and numerator cancellation exactly. [Lean derivation](ReadoutProjection.lean) · [Axiom audit](lean-axioms.txt)

| Layer-31 write contrast at the declared checkpoint | Squared energy on the answer axis | Paired 95% interval |
| --- | ---: | ---: |
| Between arms, update 64, orders averaged | 0.02134% | [0.01805%, 0.02502%] |
| Between arms, update 256, orders averaged | 0.02375% | [0.02113%, 0.02662%] |
| Between arms, update 256, order half-difference | 0.06682% | [0.05780%, 0.07718%] |
| Within linear, update 64 → 256, orders averaged | 0.01839% | [0.01785%, 0.01893%] |
| Within SiLU, update 64 → 256, orders averaged | 0.01793% | [0.01738%, 0.01847%] |

The order-dependent part sends about **2.8×** as much of its squared energy to the answer axis as the order-averaged difference at update 256. Both fractions are below 0.1%. The terminal order-averaged fractions vary across fits from **0.00740% to 0.18168%**. The pooled fraction weights the energy of each family and fit. A median family–fit squared fraction is **0.02646%**. The in-sample leading axis of the complete difference captures 72–94% in each fit, showing that the small answer-axis share coexists with strong directional structure. Those leading axes are fitted separately and have no held predictive claim.

The linked cases are reported separately. On those 19 families the final order-averaged percentage is **0.02173% [0.01397%, 0.03310%]**. Intervals resample complete questions with the three fits held fixed.

## Removing the answer axis preserves the geometric divergence

Mean matched-arm CKA goes from **0.855782 to 0.530520** across updates 64–256. After subtracting the answer-axis component it goes from **0.855782 to 0.530441**. The later decline remains visible in the orthogonal residual. The final median normalized single-linkage merge distances also move by less than **0.00048** when removing that axis from either arm. This is the zero-dimensional connectivity of the observed finite write profiles.

The analysis explains why measuring the whole late write can give a different impression from testing the two-option answer. The previous physical crossover remains the authority for the native effect. Its late-minus-early change was **+0.001056 [−0.002745, +0.004856] logits**, with mixed signs across fits. [Physical terminal test](../live_token_terminal_write_cross/RESULT.md)

CPU job **54302446** authenticated all 24 native write tapes, three prior terminal workers, and the exact output-weight shard. The frozen direction reproduces **4,008** archived crossed numerator differences to a maximum error of **5.56 × 10⁻¹⁶**. SHA-256 **`06cb595b0e5997478fdbdf3a944a16899264a8d54781a99f9a301edf674d61c8`**. Only aggregate results left HiPerGator. [Vector figure](../../../docs/demo/media/terminal-readout-geometry.pdf)
