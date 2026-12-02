# WinoGrande A/B reader calibration stop

E224 evaluated two candidate orders of a letter-choice prompt on 192 reserved WinoGrande train-L calibration cases. Untouched Llama scored **112/192 (58.33%)** after exact two-order pooling. The presentation-invariant lexical comparator scored **99/192 (51.56%)**. Untouched Llama cleared the comparator and missed the fixed 60% threshold. This stopped the reader experiment before scoring the 1,267 cases in the official development split. The benchmark reports calibration performance only.

The stage authenticated the frozen model roster and source. It scored all 384 presentations per checkpoint and tested exact repeat agreement at the admitted widths. Calibration offsets were computed from two-order scores without gold, then verified by an independent exact replay. The scorer consulted gold only after the score and offset seals. The completed scheduler records show one GPU score task and two CPU custody tasks. Source qualification and reader validation are preserved separately in the aggregate receipts.

| Early calibration endpoint | Untouched / 192 | KAM / 576 | Dot / 576 |
| --- | ---: | ---: | ---: |
| Raw both orders correct | 61 | 167 | 51 |
| Raw two-order pooled | 112 | 329 | 323 |
| Raw assigned single order | 108 | 318 | 289 |

The adapter totals are equally weighted results from three fixed seeds on the same calibration cases. These descriptive numbers do not select a new model or release the held panel. A continuation-likelihood experiment uses a separate prospective protocol.

The package contains aggregate evidence, exact stage source and generated tests. Verify the transport with `shasum -a 256 -c SHA256SUMS`. Run `python3 -B verify_aggregate.py` and compare to `independent-aggregate-verification.json` to replay the exact count and release decision from safe receipts. Raw scores, labels and token wires remain in their original custody paths.
