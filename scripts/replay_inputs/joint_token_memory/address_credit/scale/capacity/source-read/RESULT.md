# Why does the geometric read help more on technical text?

Correct address labels improved the contribution of the geometric memory read over the matched dot control more on Rust and Go documentation than on FineWeb-Edu. The difference survived putting the three sources on the same mix of lexical hits, legal prior target occurrences and body-only probability bands. All four contrasts clear the preregistered 0.01 nats per token difference and positive interval criterion.

| Technical source | Width | Original gap vs FineWeb-Edu | Gap after the common mix, central 95% interval | Gate contribution on common mix | Branch-ratio contribution on common mix |
|---|---:|---:|---:|---:|---:|
| Rust | 192 | 0.02505 | 0.03048 [0.02237, 0.03916] | 0.00401 | 0.02647 |
| Rust | 288 | 0.02709 | 0.03330 [0.02084, 0.04427] | 0.00413 | 0.02917 |
| Go | 192 | 0.03400 | 0.03620 [0.02354, 0.05137] | 0.00271 | 0.03349 |
| Go | 288 | 0.02897 | 0.03162 [0.01586, 0.04909] | 0.00199 | 0.02963 |

All quantities are nats per token. Each gap compares the geometric read’s incremental advantage over dot on the indicated source with its advantage over dot on FineWeb-Edu. The arithmetic compares fixed checkpoints with the lexical path already enabled. Its two contributions average the two possible orders of replacing the gate weight and the geometric-to-lexical target probability ratio. The ratio accounts for 87–94% of the standardized point differences. Since both branch probabilities enter that ratio, this decomposition cannot determine which trained module changed or by how much.

All 12 cells have common support. The replay includes 262,144 FineWeb-Edu tokens from 1,877 host groups and 18,432 tokens from 12 documents in each technical source, all at each seed. Central 95% Bayesian bootstrap intervals reweight hosts or documents independently by source and pair seeds across sources. These are the same already-opened source records and 12.58M-target checkpoints. Conditioning on the true token and the frozen dot model is useful for analysis. The strata cannot be used to route at inference. The study reports a remaining contrast among these corpora without identifying an effect of genre or predicting transfer to another publisher.

The [worked example](EXAMPLE.md) shows how trusting a branch more can still leave the gain smaller. The [Lean proof](ReadGain.lean) checks normalization, the exact two-order sum and how the gate affects the mixture. It also proves the positive-gate threshold for a useful geometric vote and verifies that, under the lexical cap, a geometric miss cannot increase the correct-token probability. All six theorems were checked with warnings treated as errors using only [standard axioms](ReadGain.audit).

All six HPG replay tasks (54433087) matched original intact, lexical and body-only losses at the original host or document level. The public aggregate includes exact counts for each stratum and seed with no individual prediction or source record.

- [Frozen protocol](PROTOCOL.md)
- [Bootstrap and standardization](AGGREGATION.md)
- [Aggregate results and intervals](summary.json)
