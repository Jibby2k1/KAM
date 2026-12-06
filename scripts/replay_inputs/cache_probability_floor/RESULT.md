# A guaranteed probability floor and a failed readout transfer

An exact probability repair limited the worst added next-byte loss to **0.15 nats** for every possible byte. The record verifier learned to spot edited values, and using it to reweight the read degraded native next-byte prediction on both fresh corpora. All results use the same frozen seven-byte count base, membership model and affine conditional rank. No language-model parameters were updated.

## How much does the guarantee cost?

The repair keeps each coordinate at or above exp(−0.15) times its base probability. It raises deficient coordinates to their floors and takes the required mass proportionally from coordinates with surplus. Lean verifies normalization, the floor, the total variation minimum, and the resulting log-loss guarantee. Minimum total variation certifies how much predictive mass must move. Mean next-byte loss is measured separately.

Positive numbers below mean the repair saved nats per byte over the reference. The uniform control uses the same all-byte floor and mixes toward the base by exactly the amount required to guarantee it. Intervals are paired 95% document-bootstrap intervals. The three fitted seeds stay paired in each resample.

| Previously scored diagnostic | Targets | Versus raw proposal | Versus uniform mixture |
| --- | ---: | ---: | ---: |
| Wikipedia, native | 57,344 | −0.06242 | +0.03166 [0.02755, 0.03606] |
| Wikipedia, shifted | 57,344 | +0.03415 | −0.00104 [−0.00478, 0.00301] |
| Senate, native | 32,768 | −0.12259 | +0.07818 [0.06627, 0.09047] |
| Senate, shifted | 32,768 | +0.02921 | +0.03045 [0.02092, 0.04043] |

On untouched books and Senate text, the repair cost 0.02488 and 0.17239 nats/byte against the raw proposal and saved 0.08340 and 0.08955 against the uniform mixture. It enforced the floor in every arm over all ten panels. The independent dense reconstruction checked 1,280 real targets. [Worked example](METHODS.md) · [Lean proof](ProbabilityFloor.lean) · [Compiler and axiom audit](lean-verification.txt)

## Authenticity and utility

The nested verifier sees how plausible the supplied value is immediately before its record location. The query-only control sees query plausibility, agreement among other records, depth and lag. The two models fit authentic-versus-alternate pairs and choose reweighting strengths on separate Wikipedia articles. The shortlist, cache membership, and total distant mass are fixed when they rerank. Eight new Gutenberg books and eight new Senate issues each yield 32,768 target bytes per condition. The +3 substitution offsets were withheld from fitting and strength selection.

| Fresh cohort | +3 authenticity accuracy, query to source | +3 nats saved vs unverified | Native nats saved vs unverified | +3 nats saved vs query |
| --- | ---: | ---: | ---: | ---: |
| Gutenberg | 76.71% → 83.45% (121,404 pairs) | −0.05269 [−0.06082, −0.04366] | −0.11356 [−0.12241, −0.10304] | +0.00958 [0.00725, 0.01180] |
| Senate | 77.74% → 85.43% (118,658 pairs) | +0.01468 [0.00516, 0.02462] | −0.05711 [−0.06558, −0.04879] | +0.00149 [−0.00085, 0.00380] |

Pair counts are per seed. The registered joint transfer criterion failed. Only the Senate passed the minimum improvement on the withheld shift, and both exceeded the 0.002-nat native cost limit. Under the same-dose intervention on +3 banks, removing support for the correct value hurt more than removing matched wrong-value support in both corpora. The unverified gaps were 0.26133 nats on 19,237 book targets and 0.15173 on 19,114 Senate targets. The source-aware reweighting reduced these gaps to 0.15314 and 0.13406, respectively. These interventions show sensitivity to correct-value support at the frozen addresses. The artificial edits and byte-level objective limit the result to this cache and these held distributions.

The fresh window audit screened 97,051 unique candidate blocks against 110,838,609 prior offsets. It found 1,815 shared exact 128-byte blocks and excluded candidate windows containing them. This audit covers the pinned tapes. The source preparation manifest initially mislabeled Gutenberg ID 707. The downloaded and scored text was E. W. Hornung’s *Raffles: Further Adventures of the Amateur Cracksman*. Its ID, bytes and checksums were fixed throughout. [Title audit](source/title-audit.json) · [Tape receipt](tape-receipt.json)

![Probability floor tradeoffs, next-byte likelihood changes, and held authenticity accuracy](../../../docs/demo/media/cache-floor-verifier.png)

[Registered protocol](PROTOCOL.md) · [Aggregate results with paired intervals](result.json) · [Reproduction and HPG receipts](REPRODUCTION.md)
