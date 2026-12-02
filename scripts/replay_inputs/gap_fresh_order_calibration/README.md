# GAP order sensitivity and label-free calibration

E209 evaluates seven frozen Llama 3 8B Instruct checkpoints on annotated candidate choice: untouched Llama, three matched KAM adapters, and three matched dot adapters. A correct answer must select the annotated candidate from two marked names. The primary question is whether KAM's advantage on answering both presentation orders survives a fresh source split, and whether correcting one shared choice-letter offset lets a single presentation approach two-order pooled accuracy.

The original GAP team’s validation split supplied 96 calibration cases from distinct normalized Wikipedia titles. Its test split supplied 384 held cases from distinct titles. Each set is balanced across the four prespecified pronoun and native candidate strata and assigned half forward and half mirror for one-pass evaluation without using labels. Independent source verification checked the original spans and zero exact selected overlap with the known title and E191 reservations. Disjointness is scoped to exact matches in the selected population and recorded reservation inventory. The GAP development split remained unopened.

## Held results

The untouched denominator is 384. Each adapter aggregate uses the same 384 sources across three fixed seeds and has 1,152 seed–case cells. The totals describe an equal-weight mean across seeds on the same source cases. Exact ties count as incorrect.

| Correct selections | Untouched / 384 | KAM / 1,152 | Dot / 1,152 |
| --- | ---: | ---: | ---: |
| Raw forward | 298 | 845 | 708 |
| Raw mirror | 277 | 821 | 748 |
| Raw both orders correct | 215 | 577 | 336 |
| Raw two-order pooled | 314 | 941 | 940 |
| Raw assigned single order | 292 | 838 | 713 |
| Corrected forward | 316 | 937 | 933 |
| Corrected mirror | 295 | 862 | 871 |
| Corrected both orders correct | 254 | 757 | 766 |
| Corrected two-order pooled, by common-shift identity | 314 | 941 | 940 |
| Corrected assigned single order | 312 | 921 | 923 |
| Raw pooled correct, strict-both criterion failed | 99 | 364 | 604 |
| Raw any-order oracle, using gold | 360 | 1,089 | 1,120 |

The pooled-to-strict loss counts pooled successes where at least one raw view was wrong or tied. The supplied gold-assisted oracle asks whether either raw answer is correct. It describes how much an oracle could gain by choosing between these two outputs.

- **Strict raw both orders.** KAM gained 20.92 percentage points over dot (conditional paired 95% interval +17.19 to +24.74), passing the registered ≥10-point, positive lower-bound, all-seed-sign gate. The seed effects were +24.22, +14.32 and +24.22 points.
- **Raw two-order pooled.** The gain was 0.087 points (conditional 90% interval −0.955 to +1.128, 95% interval −1.128 to +1.302). The registered ±5-point equivalence gate passed. Per-seed effects were −0.26, +0.26 and +0.26 points.
- **Raw order loss.** KAM had 20.83 points less pooled-to-strict loss (conditional 95% interval −24.83 to −16.84 for KAM minus dot). Exactly, the strict difference of 241 seed–case successes comprises one more pooled success and 240 fewer pooled-to-strict losses.

The calibration competence gate used untouched Llama at 75/96 on two-order pooling versus 53/96 for nearest annotated mention, a +22.92-point difference. On held the nearest reference was 193/384. The following differences are paired using the fixed one-pass order.

| Correction effect in percentage points | Untouched | KAM | Dot |
| --- | ---: | ---: | ---: |
| Corrected minus raw one pass | +5.21 | +7.20 | +18.23 |
| Conditional 95% interval for improvement | [+0.78, +9.64] | [+2.52, +11.98] | [+12.50, +23.78] |
| Corrected one pass minus two-order pooled | −0.52 | −1.74 | −1.48 |
| Conditional 90% interval for equivalence | [−3.39, +2.34] | [−4.60, +1.13] | [−3.99, +0.95] |
| Cases or seed–case cells where the two decisions disagree on correctness | 46 | 142 | 119 |

Corrected one pass met the prespecified ±5-point equivalence margin for all three arms. It can still change which cases are answered correctly. The 90% interval is the registered test for practical equivalence. The 95% and 90% intervals are conditional on the fixed checkpoints and use 8,192 paired normalized-title resamples. Statistical uncertainty here concerns source sampling within this marked-candidate task.

## What the offset corrects

Let $f$ and $m$ be the raw A-minus-B logit margins under forward and mirrored order. The common center is $c=(f+m)/2$ and the order-adjusted margin is $d=(f-m)/2$. With forward gold sign $y$, raw pooled correctness is $yd>0$, while raw both-order correctness requires $yd>|c|$. Subtracting a shared constant $b$ from the raw letter score in either presentation changes its center to $c-b$ and preserves $d$ algebraically. The corrected pooled row in the table follows from that identity and the producer’s numerical cancellation check. The single-order path applies $b$ to its observed logit difference and accounts for its known presentation order.

Each checkpoint's $b$ was sealed as the mean of $c$ on 96 calibration cases with both orders scored and gold unopened. The calibration competence check used gold only after the offsets were sealed. The exact offsets in raw logit units are in [calibration-offsets.json](receipts/calibration-offsets.json).

| Offset | Untouched | 731201 KAM | 731211 KAM | 731221 KAM | 731201 Dot | 731211 Dot | 731221 Dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibration mean center | 1.039388 | 1.041016 | 1.042318 | 0.988281 | 1.336589 | 1.130534 | 1.213216 |

Mean absolute held center fell by 0.4457, 0.5005 and 0.8122 raw logit units for untouched, KAM and dot. Their respective 95% intervals were [−0.5178, −0.3699], [−0.5649, −0.4318] and [−0.8670, −0.7539]. Under correction, strict accuracy and pooled accuracy remain distinct endpoints. This experiment establishes an order-sensitivity difference and comparable pooled accuracy for the matched checkpoints on the selected source population. The outcome is marked-candidate accuracy. A separate end-to-end timing experiment would be needed to measure a deployment speedup.

## Replay

The aggregate verifier requires Python 3.9 or newer. The generated fixture replay uses Python 3.10 or newer with NumPy. The verifier authenticates the eight aggregate receipts, checks exact count/rate and order-loss identities, and recomputes the fixed-seed differences and registered decisions from the authenticated intervals. The interval endpoints are carried as sealed aggregates. Regenerating them requires the private paired outcomes.

```sh
shasum -a 256 -c SHA256SUMS
replay=$(mktemp -d)
python3 -B verify_aggregate.py > "$replay/check.json"
cmp "$replay/check.json" independent-aggregate-verification.json
python3 -B reader-stage/fixture_score_e209.py --output "$replay/fixture.json"
cmp "$replay/fixture.json" reader-stage/generated-score-fixture.json
```

[Held decision](receipts/held-decision.json) has the exact checkpoint metrics, confidence intervals and seed signs. [Source qualification](receipts/source-qualification.json), [independent selection](receipts/independent-selection.json) and the two role-source receipts record counts and private-stream digests. [Analysis protocol](reader-stage/ANALYSIS_PROPOSAL_E209.md) and [score lock](reader-stage/SCORE_LOCK_E209.json) define the frozen gates. The historical reader handoff records prelaunch status and paths. Exact reader, source, and transport code are supplied for inspection and authorized execution with separate materialized roles. The package inventory is limited to source, protocol, aggregate receipts, checkpoints’ metadata, and the generated fixture.

On HiPerGator, the calibration and held reader jobs **53749040** and **53750769** complete on Joel's RTX PRO 6000 in **1:47** and **2:29**. The fixed-offset fit takes **0:04** on UF DSI. The first calibration grader attempt omits a required role flag and stops before grading. Its retry uses the same frozen state and exits in **0:03**, and held grading finishes in **0:04**. The reader times are full job durations from the original account logs. Matched single-pass and two-pass latency have no separate measurement in this experiment. [Independent scheduler and reader receipt hashes](HPG_RECEIPTS.sha256)
