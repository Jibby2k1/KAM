# How much of a better memory read reaches the prediction?

The previous experiment found a small advantage when a recurrent state chose how to reweight older text. Two factors determine the effect. The state must shift mass toward the right token, and the memory being edited must contribute enough to that token's complete prediction. We measured both on the same frozen models.

Suppose the correct token has probability 0.10. If editable memory supplies 0.005 and the new read doubles that contribution, the final probability is 0.105. If editable memory supplies 0.05, the same doubling brings the final probability to 0.15. In the actual model, let ρ be the fraction of the reference token probability supplied by editable memory and let r be the factor by which the read changes that contribution. The ratio of new to reference probability is (1+ρ(r-1)). Its logarithm is the log-loss improvement. [Checked Lean derivation](ReadLeverage.lean)

![A small part of the bounded gain is realized by each learned read. The realized gain is larger in the bands where editable memory supplies more of the correct-token probability.](../demo/recurrent-read-leverage.png)

The left panel compares learned gain with a target-aware ceiling on the same frozen decoder. The right panel groups eligible tokens by the reference fraction ρ. The bins use the observed token retrospectively. They describe the fitted models' behavior and are not an inference-time gating rule.

## The existing read has room to improve

| State | Learned gain (millibits/byte) | Bounded target-aware gain (millibits/byte) | Fraction reached |
| --- | ---: | ---: | ---: |
| GRU | 0.665 [0.388, 0.952] | 10.341 [9.356, 11.369] | 6.4% |
| Additive scan | 0.330 [0.108, 0.549] | 10.339 [9.352, 11.370] | 3.2% |
| Signed-product scan | 0.544 [0.305, 0.786] | 10.337 [9.351, 11.367] | 5.3% |

The ceiling puts the maximum permitted tilt on the actual next token in each eligible class and the minimum on the others. It preserves the decoder, the gate, the candidate set, and the mass of each lexical class. The large gap shows that the existing tilt bound and receiver admit larger gains on this archive. The ceiling has access to the answer, so it gives no estimate of how much of that gap a model can learn from the prefix.

The unweighted log score of the editable mass decreases on average for all three reads. The complete prediction still improves. The GRU loses 0.59 millinats per eligible token when the reference share is below 5%, and gains 34.24 millinats when that share is at least 50%. About 46% of the editable targets fall in the lowest band and about 20% in the highest. The exact ratio explains why the complete loss can favor these reallocations, even though a conditional ranking score can go down. This provides a concrete reason to measure ordinary likelihood alongside conditional retrieval.

## Which occurrence did the model use?

The reader averages occurrence scores before assigning probability to a token within a lexical class. Exchanging two scores for occurrences of the **same** token inside the same class leaves the mean and the output unchanged. Exchanging scores for **different** candidate tokens can change the output. Across the nine fits and three checkpoint ages, 216 same-token exchange checks agreed within floating-point tolerance. A training objective that sees only this next token cannot determine which of those same-token occurrences should get credit from that read. The claim concerns this receiver; later prediction can distinguish the occurrences if a model preserves their identities and they predict different continuations.

## Replay scope

All nine HiPerGator tasks in array 55222599 completed successfully on RTX GPUs without new Bala reservations. The replay authenticates each checkpoint and reproduces the original per-host count, learned and rotated log scores. Ages 0 and 256 use the same 32 archival hosts available at those checkpoints. The endpoint is 128 already-open development hosts, 32,768 bytes, and 1,781 eligible targets. Intervals resample hosts while pairing the three seeds. No new optimization or independent-source scoring is part of this diagnostic. [Matched model study](NATIVE_RECURRENT_ADDRESS.md) · [Aggregate replay results](RECURRENT_READ_LEVERAGE_RESULTS.json)
