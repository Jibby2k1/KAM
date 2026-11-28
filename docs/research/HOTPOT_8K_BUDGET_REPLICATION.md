# Independent 8K HotpotQA replication of the locked layer allocation

The output-selected schedule reached **53.13%** mirrored endpoint accuracy versus **47.01%** for Flash on 256 fresh questions. The paired gain was **+6.12 percentage points** [−2.08, +14.19]. It was positive in all three seeds and fell short of the prespecified replication criteria because its interval included zero. Batch-one prefill latency was **9.28% lower** than Flash at the same measured peak allocation.

## Locked protocol

Retest the Flash-output reconstruction schedule that reached 59.64% mirrored accuracy on the first 8K HotpotQA panel. Keep the schedule locked and compare it with Flash, uniform eight-block shortlisting and the same-cost alternating four/twelve policy on a larger, previously unused shard.

- Draw 128 linked and 128 unlinked hard bridge questions from the second publisher training shard. Reserve all known question IDs and exclude support and foil title overlaps with the first study. Keep the first study's endpoint selection rule, prompt and A/B mirroring. Tokenize and verify every 8K prompt before model inference. Audit exact overlap with adapter training documents. [Publisher shard](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/distractor/train-00001-of-00002.parquet)
- Use the same three frozen checkpoints. Measure the paired output-selected minus Flash accuracy across all questions as the primary endpoint. Count replication when this gain is at least five percentage points, its paired 95% interval is above zero, and at least two seeds show a gain.
- Report the output schedule against alternating as the equal-budget mechanistic comparison and report the linked and unlinked results. Interleave fifteen batch-one prefill repetitions at the exact 8K width on HPG.

The frozen manifest excluded 23,324 reserved question IDs. The 768 support and foil passage IDs were distinct and disjoint from the prior fixture. The preparation script excluded overlapping normalized support and foil titles. The adapter-training source audit found zero exact matches for the included support and foil passages. All 512 mirrored prompts were exactly 8,192 tokens. Both the selected and alternating schedules used sixteen four-block and sixteen twelve-block layers.

## Mirrored endpoint accuracy

| Fresh cohort | Questions | Flash | Uniform protected eight | Alternating four/twelve | Output-selected | Selected − Flash, points [95% interval] | Selected − alternating, points [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 256 | 47.01% | 46.74% | 48.57% | 53.13% | +6.12 [−2.08, +14.19] | +4.56 [−1.43, +10.55] |
| Linked | 128 | 42.19% | 37.76% | 42.71% | 48.18% | +5.99 [−5.73, +17.71] | +5.47 [−2.60, +13.54] |
| Unlinked | 128 | 51.82% | 55.73% | 54.43% | 58.07% | +6.25 [−4.95, +17.45] | +3.65 [−4.95, +12.24] |

The three per-seed gains over Flash were +5.08, +6.25 and +7.03 points. The selected schedule improved over uniform protected eight by +10.42 points [1.56, 19.27] in the linked stratum and +2.34 [−7.03, +11.46] in the unlinked stratum. Those are secondary comparisons. Intervals resample question families conditional on the three checkpoints. Mirrored accuracy uses the change in the A/B logit margin when both supplied endpoints swap order. The task measures conditional endpoint choice.

## Full-model prefill on HPG

| Policy | Wall p50 | Wall p95 | Incremental allocated peak |
| --- | ---: | ---: | ---: |
| Flash | 444.70 ms | 445.83 ms | 935.17 MiB |
| Uniform protected eight | 403.48 ms | 403.81 ms | 935.17 MiB |
| Alternating four/twelve | 403.37 ms | 403.80 ms | 935.17 MiB |
| Output-selected | 403.43 ms | 403.93 ms | 935.17 MiB |

Timing used fifteen interleaved trials per policy on one RTX PRO 6000 with seed 731201. The independent sample confirms the measured prefill reduction. Its primary and equal-budget quality intervals both include zero, so the earlier +16.93-point pilot gain remains provisional.

[Numerical results and per-seed outcomes](../../results/general_benchmarks_hotpot_8k_replication/summary.json) · [Frozen manifest](../../results/general_benchmarks_hotpot_8k_replication/replication-manifest.json) · [Raw outcomes and timing trials](../../results/general_benchmarks_hotpot_8k_replication/outcomes.json.gz) · [Resumed HPG tasks](../../results/general_benchmarks_resumed_hpg_nov28/tasks.tsv) · [Replay script](../../scripts/summarize_kam_hotpot_8k_replication.py)
