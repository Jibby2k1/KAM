# E176 · Retention at fixed exposure, measured fit time, and selected acquisition

After the same 64 PG-19 updates, KAM gains **0.02283** nats per token on new held text and dot gains **0.06779**. The result is similar at the matched measured fit-time budget. KAM's old-domain NLL falls slightly and dot's rises. Different amounts of new learning separate those comparisons from retention at equal acquisition. [Held aggregate](receipts/held-aggregate.json)

| Endpoint | KAM new gain | Dot new gain | KAM old loss change | Dot old loss change | Raw old-change difference, KAM − dot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed age 64 | 0.02283 | 0.06779 | −0.00274 | +0.03385 | −0.03658 [−0.04141, −0.03193] |
| Measured fit time | 0.02261 | 0.06764 | −0.00271 | +0.03368 | −0.03639 [−0.04129, −0.03151] |
| Dev-selected similar acquisition | 0.01701 | 0.01202 | −0.00143 | +0.00583 | −0.00726 [−0.01048, −0.00319] |

NLL changes use nats per target token. Old loss weights Wiki and Python equally. Positive new gain denotes lower new-text loss. Negative old-change values denote lower old-text loss. The old-change difference uses paired 95% intervals.

## The held gain-equivalence gate missed

The final row locks checkpoints on **32** separate books before held evaluation. KAM uses ages **32, 32, 20**. Dot uses **6, 6, 4**. Both readers clear the 0.010 mean held-gain floor, and all six held gains fall inside the corresponding observed development calibration ranges. Their achieved KAM-minus-dot held-gain difference is **+0.004997**, with paired 90% interval **[0.003266, 0.006902]**. The upper limit exceeds the prespecified **+0.005** equivalence boundary.

Correcting the old loss to a 0.015 target with the frozen development slopes gives a descriptive **−0.00983 [−0.01289, −0.00712]** nats for KAM minus dot. All three seed directions agree. The acquisition gate still prevents a matched-learning retention claim. The released selection and held score preserve the decision and the fixed-time and fixed-exposure comparisons. [Frozen development selection](receipts/selection-before-held.json) · [Exact slope-correction bounds](https://github.com/Jibby2k1/KAM/tree/main/scripts/replay_inputs/matched_gain_retention_lean)

## Absolute held test scores

| Reader and endpoint | New PG-19 perplexity | New token accuracy | Old Wiki perplexity | Old Code perplexity |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 15.693 | 44.983% | 11.912 | 4.502 |
| Frozen KAM origin | 14.189 | 44.922% | 10.299 | 4.201 |
| Frozen dot origin | 14.220 | 44.889% | 9.229 | 4.121 |
| KAM, fixed age 64 | 13.868 | 45.119% | 10.303 | 4.176 |
| Dot, fixed age 64 | 13.288 | 45.482% | 9.894 | 4.113 |
| KAM, measured fit time | 13.872 | 45.099% | 10.305 | 4.176 |
| Dot, measured fit time | 13.290 | 45.472% | 9.891 | 4.113 |
| KAM, dev-selected acquisition | 13.949 | 45.085% | 10.316 | 4.182 |
| Dot, dev-selected acquisition | 14.050 | 45.072% | 9.333 | 4.123 |

Perplexity is the exponential of the mean per-seed NLL. The new panel covers **49,152** target tokens across **96** books. The two old panels cover **12,288** Wiki tokens and **16,384** Python tokens. The shared budget is **19.970 seconds** of synchronized forward, backward, and optimizer updates. The six attained endpoint times consume **93.9–100%** of that budget. The timing comparison uses the same RTX PRO 6000 device family and software path and excludes checkpointing and development scoring. [All measured ages, labels and times](receipts/held-aggregate.json)

## Training and source custody

The three paired fits use the same pinned Llama 3 backbone, exact seed-matched age-256 model and optimizer origins, 2,162,688 trainable parameters per arm, and identical ordered 4×512-label batches. The six native continuations use the same clipped AdamW and cross-entropy plus 0.5 forward KL schedule. The development plan locks fixed age, measured timing choices and picked ages before the held scorer can see isolated native data. The unmatched domain results use paired resampling over seeds and separate source families.

The new books come from the publisher's training partition, with disjoint study roles and no exact audited prior windows. The original archive census isolated **11** matches only in intentionally reused old-development validation probes. The separate prefit audit reconstructed both original 80,000-token validation tapes bitwise and authenticated the overlaps by publisher bytes, document family and token position. All held and new panels remain independently admitted. [Source qualification and exact reuse verification](source/README.md) · [Admitted seal](receipts/admitted-data-seal.json)

Fit tasks **53740484_0**, **_1**, **_2** complete in **2:26**, **2:29**, and **2:29**, respectively, on one Joel GPU each. Dependent CPU seal **53740485** completes in **0:15**. Held scorer **53741920** completes in **2:01**. [Scheduler accounting](receipts/slurm-accounting.txt)

```sh
shasum -a 256 -c SHA256SUMS
python3 -B verify_public.py
```

The portable aggregate check rederives development checkpoint choices, calibration ranges, held contrasts and eligibility decisions. Repeating the paired intervals needs the private native data and pinned checkpoints.
