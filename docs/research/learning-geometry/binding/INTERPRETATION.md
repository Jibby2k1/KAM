# A four-view score can come entirely from the reader

A fixed decoder can give V and W probability ¼ each on every input. Give the one-token reader C probability ½ on each. With 30% memory, the old forecast assigns both candidates 0.325. Replace half of C by a one-hot vote for the continuation selected by a unique longer match. The selected token now has probability 0.400, the foil 0.250. Both calculations leave 0.350 on other tokens.

The reader alone produces **four correct pairwise decisions**, a cue interaction of log(8/5) ≈ 0.4700 and a zero sham interaction. The decoder has learned nothing in this construction. A positive score after adding the reader is a check of its behavior. Claims about the decoder require measuring it with the reader removed.

## What the six edits identify

Use the same two token identities throughout. In order, the views are original, value swap, cue swap, both swaps, sham swap, sham plus value swap. Let zᵢ = log pᵢ(V) − log pᵢ(W). The longer match selects V, W, W, V, V, W. For the three contrasts,

- D = (z₀ − z₁ − z₂ + z₃) / 4 measures the cue × value interaction.
- H = (z₀ − z₁ − z₄ + z₅) / 4 measures the nearby sham interaction.
- E = D − H = (z₃ − z₂ + z₄ − z₅) / 4. The shared views disappear entirely.

D and H vanish together exactly when the six log odds admit an additive description with a baseline and separate value, cue and sham effects. E alone can vanish when the two interactions are equal and arbitrarily large. These are statements about observed log odds on six cells. They impose no architectural constraint on the computation producing them.

The earlier *EvidenceBinding* certificate gives the sharp three-of-four ceiling under its additive representation. The converse question here is how many decisions a positive D guarantees. The answer is only **one**, even when H = 0. The scores (4, 1, 1, −1, 4, 1) witness this. A separate construction in `no_reversal` makes D = E as large as desired with V preferred in every view. Report complete quartets separately.

## Why both scores must rise at a fixed decoder state

On one view, let s and f identify the selected token and foil. Write a for the fixed memory share and L for the one-hot long vote. Replacing C by (C + L)/2 adds a(1 − C(s))/2 to the final selected mass and removes aC(f)/2 from the foil. For 0 < a < 1, 0 < C(s) < 1 and C(f) > 0, both changes strictly favor the selected token. Full-vocabulary masses enter the mixture before taking the ratio. Keep each view’s decoder state fixed across readers. The state may vary between views.

Let gᵢ > 0 be the gain in log odds of the selected token over the foil. Expressed in V-versus-W order the six changes are (+g₀, −g₁, −g₂, +g₃, +g₄, −g₅). Thus

- ΔD = (g₀ + g₁ + g₂ + g₃) / 4 > 0.
- ΔE = (g₂ + g₃ + g₄ + g₅) / 4 > 0.
- ΔH = (g₀ + g₁ − g₄ − g₅) / 4. Its magnitude is at most (|g₀ − g₄| + |g₁ − g₅|) / 4.

Keeping the long vote fixed under sham edits does not force ΔH to vanish. In the example, changing both bare probabilities to ⅓ on the sham views gives those views a smaller log lift of log(55/37). H becomes positive. Exchanging which views have the two bare states makes H negative.

## Formal scope

`MatchedSham.lean` uses `net` for E. The file proves the algebra, the odds comparison, and the constructed examples over real numbers. The null is exact per item. Averaging can hide opposite interactions. Preserving C and selecting the stipulated long vote are assumptions supplied by the edit design. The certificate does not verify the data, the scoring implementation, training or internal mechanisms. Edits may also change other cues.
