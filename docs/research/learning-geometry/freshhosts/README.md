# The suffix advantage replicated on fresh Web hosts

The composite beat all three alternatives on 98,304 predictions from 384 new FineWeb-Edu host families. Each host supplied four windows with 64 scored labels each. The same packed two-token predictor and vote rules were frozen before acquisition. No retraining or tuning.

| Predictor | Nats per token | Perplexity | Savings with composite, millinats per token [adjusted interval] |
|---|---:|---:|---:|
| Bare | 3.070180 | 21.546 | 121.92 [103.86, 141.16] |
| One-token | 2.963275 | 19.361 | 15.01 [12.08, 18.20] |
| Rotated | 2.974225 | 19.574 | 25.96 [22.19, 30.05] |
| Composite | 2.948262 | 19.073 | — |

All lower bounds exceeded 1 millinat. We used 48,000 paired whole-host bootstrap samples and kept the original Bonferroni tails of 0.025/16 even with only eight statistics. The one-token control shares the length-dependent mass schedule of 0%, 8% or 30%. Its comparison isolates the benefit of reallocating half the vote to the longest matches, capped at four tokens. The earlier Web estimate was 15.34 millinats.

Against bare counts, hits contributed +173.57 and active misses −51.65 millinats per all targets. The 44,442 unmatched positions were unchanged. The most frequent fitted target contributed 2.13 millinats of the gain. All three votes share support.

The first 384 qualifying families came from 512 offers. The screen rejected 20 windows for overlap before filling the panel. An additional exact audit found seven repeats within rows, allowed under the frozen rules, and zero 32-token matches between rows or with the fit or either previous panel. Freshness is relative to the checked archive. The collection and tokenizer were familiar, prior URL screening covered the shard, and host aliases may escape detection. This confirms same-collection transfer only.

[Prospective protocol](PROTOCOL.md) · [Inherited rules](ORIGINAL.md) · [All statistics](aggregate.json)
