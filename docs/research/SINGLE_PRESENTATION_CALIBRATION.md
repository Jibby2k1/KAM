# Can one presentation recover the mirrored evidence score?

The matched evidence-loss experiment reached 67.58% mirrored accuracy on fresh 8K HotpotQA with protected attention. It got both individual answer orders right on 32.42% of questions. Mirroring combines two model forwards and cancels a shared preference for the A or B slot. This follow-up tests whether a constant, estimated on independent questions, recovers enough of that benefit with one forward. [Matched evidence-loss result](EVIDENCE_LOSS.md#hpg-result-and-decision)

## Locked replay rule

For each seed, training arm, objective, inference policy and width, take the median of the raw pair centers on the corresponding first 128-question HotpotQA panel. The pair center is the average of the two B-minus-A scores and requires the pairing and scores only. Freeze the resulting scalar. For a single unseen presentation, subtract its condition's scalar from the raw B-minus-A score. Pick B if positive and A if negative. Count a tie as wrong. The primary target is the disjoint 256-question fresh HotpotQA panel at 8K after protected training with evidence and protected inference. The 128 MuSiQue questions at both widths check transfer across sources. The fresh and MuSiQue labels enter scoring only.

Report the expected one-presentation accuracy under uniform choice order by averaging the two individual correctness flags per question. Also report both-orders accuracy and mirrored accuracy, with paired family-bootstrap intervals conditional on the three seeds. Use the already recorded held-out logits. The first HotpotQA panel has changed role to calibration for this diagnostic. This analysis was registered after the main outcome, ahead of reading per-presentation calibration results. It adds no GPU work. It compares one scored presentation with two and does not estimate latency from those counts.

## Selective second pass

After evaluating the constant offset, lock the second-pass thresholds to the 10th, 25th and 50th percentiles of the absolute calibrated first-pass margins on the same independent calibration panel. Estimate a separate threshold for each condition and seed without labels. Request the swapped order when the calibrated magnitude is at or below the threshold, then use the usual mirrored rule. Compare to the expected gain from an equally frequent random second pass, matched by seed on the realized held-out fallback rate. The primary diagnostic is the 25% target on the same 8K protected condition. Report the achieved second-pass rate and expected forward count. The policy can route to the second forward from the first pass alone.

## Replay results

On fresh 8K HotpotQA with protected training and inference, a fixed offset raised expected one-presentation accuracy from **59.83% to 63.67%** (+3.84 points [2.15, 5.53]). Both-orders accuracy rose from 32.42% to 42.06%. The calibrated one-presentation score was 3.91 points below full mirroring [−6.38, −1.43]. Flash showed a similar improvement from 73.37% to 77.34%, with mirrored accuracy at 80.21%.

| Trained and evaluated policy | One calibrated pass | Low-margin second pass at the 25% target | Realized second-pass rate | Equal-cost random second pass | Always mirror |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 63.67% | **66.67%** | 29.88% | 64.89% | 67.58% |
| Flash | 77.34% | **79.82%** | 27.99% | 78.14% | 80.21% |

In the protected condition, low-margin selection beat the random second pass by 1.78 points [0.45, 3.11]. Its gap to always mirroring was −0.91 points [−2.54, +0.72], using an expected 1.30 forwards per question versus 2.00. The gain over random was clearer in unlinked cases (+2.95 points [0.97, 4.90]) than linked cases (+0.49 [−1.25, 2.23]). The protected unlinked cohort still trailed full mirroring by 2.47 points. At 8K on MuSiQue, one calibrated protected pass scored 53.52% versus 54.43% mirrored, with a paired interval spanning zero. Forward counts describe the replay workload. Batched Flash or a sequential fallback can have different latency costs per forward.

Lean verifies the exact reason a global offset only recovers some of the paired benefit. Let the two raw B-minus-A scores be (a) when A is correct and (b) when B is correct. Both orders are recovered by offset (c) exactly when its distance from the pair center ((a+b)/2) is smaller than the half-gap ((b-a)/2). Full mirroring cancels the offset. Lean also verifies an example in which every pair has a positive mirrored decision but their permissible offset intervals are disjoint. [Answer-order proof](AnswerOrder.lean)

[Replay outcomes and all thresholds](../../results/general_benchmarks_evidence_loss/single-presentation.json) · [Replay code](../../scripts/analyze_kam_single_presentation.py)

## Live timing protocol

Time all three matched supervised seeds under their training runtimes on HPG RTX PRO 6000. Hash-select 16 linked and 16 unlinked questions from the fresh 8K panel and assign half of each stratum to each first order. Compare one calibrated prefill, always-mirror with batch two, always-mirror with two serial singleton prefills, and the locked sequential gate from the 25% calibration threshold. Warm each policy and collect three wall-clock samples per question in hash-interleaved policy order. The measured interval includes score readback, the routing decision and the requested model forwards. Prompt construction and device input transfer occur before timing. Report median and p95 over request medians and check live decisions against the archived batched logits.

## Measured 8K HPG latency

| Runtime | Policy | p50 ms | p95 ms | Mean ms | Prefill forwards per request |
| --- | --- | ---: | ---: | ---: | ---: |
| Protected | Single calibrated | 412.82 | 413.37 | 412.41 | 1.00 |
| Protected | Always mirror, batch two | 819.54 | 820.54 | 818.68 | 2.00 |
| Protected | Always mirror, serial | 825.70 | 826.68 | 824.78 | 2.00 |
| Protected | Low-margin second pass | **413.12** | **826.52** | **541.28** | 1.31 |
| Flash | Single calibrated | 451.16 | 453.44 | 451.25 | 1.00 |
| Flash | Always mirror, batch two | 892.40 | 897.01 | 892.34 | 2.00 |
| Flash | Always mirror, serial | 902.19 | 906.61 | 902.49 | 2.00 |
| Flash | Low-margin second pass | **451.21** | **902.44** | **507.70** | 1.13 |

For protected inference the gate reduced mean latency by **33.88%** and median latency by **49.59%** relative to batched mirroring. The p95 increased by 0.73%, reflecting sequential work for routed requests. Flash showed reductions of 43.10% at the mean and 49.44% at the median, with p95 up 0.60%. Flash routed 12.50% of this fixed timing sample, compared with 27.99% across the full held-out replay. Compare latency policies within each runtime.

Every live gate decision and fallback choice agreed with the archived batched scores for all 96 requests per runtime. The timed workload is uncached, with one request in flight and its input already on the GPU. The measurements exclude corpus search, tokenization, network time and queueing. GPU jobs 53259140, 53259141 and 53259142 covered the three eligible HPG allocations. [Live timing summary](../../results/general_benchmarks_evidence_loss/second-pass-timing-summary.json) · [Raw wall-clock samples](../../results/general_benchmarks_evidence_loss/second-pass-timing-outcomes.json.gz) · [Frozen calibration thresholds](../../results/general_benchmarks_evidence_loss/second-pass-calibration.json)
