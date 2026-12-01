# Same-team game-key switching in frozen readers

> The information used here was obtained free of
> charge from and is copyrighted by Retrosheet.  Interested
> parties may contact Retrosheet at "www.retrosheet.org".

Two true same-day records share the date, park, home club and visiting club. Keep both lines in view and change only the queried game slot. The winner switches in the reversal cohort and stays fixed in the stable cohort. On 1983 held-out games, count a source as correct when every queried slot and role is right in both record orders after pooling each mirrored A/B pair. [Natural source and exact keys](../retrosheet_same_identity_reader/README.md)

| Frozen reader | Winner-change sources, strict | Stable sources, strict |
| --- | ---: | ---: |
| SmolLM3 BF16 on Metal | 0/12 | 1/8 |
| Untouched Llama BF16 on HPG | 0/12 | 2/8 |
| KAM adapters, three registered seeds | 0/12 each | 0, 0, 2 of 8 |
| Dot adapters, same seeds and frozen Llama | 0/12 each | 0/8 each |
| Exact displayed-record lookup and comparison | 12/12 | 8/8 |

Neither matched adapter recovers a complete reversal unit, and their primary paired gate misses. The secondary pooled stable-control NLL is 0.02678 nats lower for KAM than dot [0.00852, 0.04385], with all three favorable seeds. This distinct small stable-cohort metric does not establish reversal transfer. [CUDA aggregate and paired intervals](receipts/cuda/aggregate.json) · [Apple aggregate](receipts/apple/aggregate.json)

The three-way guard has 40 pooled questions in each of the valid, missing-date and ambiguous-slot cells. SmolLM3 rejects all 80 nonunique or missing cases, and all 40 valid cases. Untouched Llama accepts all 40 valid cases and correctly answers 22. It rejects zero missing and zero ambiguous cases. The CUDA adapter arms accept 37–39 valid cases and correctly answer 18–20. They also reject zero in both invalid cells. The development-only confidence threshold has no operating point that permits at least 75% valid retention and zero invalid acceptance in any reader. The exact typed selector handles all displayed records according to the task's explicit uniqueness rule.

The original CUDA implementation failed at the mixed-precision contract and the next retry at the dot adapter's Boolean-mask dtype. The final runtime uses the existing autocast helper and the same validity bits in the required adapter dtype. All seven generated model canaries run before any scored natural row. The original held inputs, exact model checkpoints, score function and decision thresholds stay fixed. Joel Harley job **53707823** completes in **2:56** on one RTX PRO 6000. The independent Apple branch is unchanged. [Retry and execution protocol](cuda/protocol.json) · [Scheduler accounting](receipts/cuda/scheduler.txt)

## Replay

Use the source panel materializer linked above to regenerate the counts and separate blind and truth files. Each device directory binds its original score and grade code. The frozen source and model paths, loader paths and output directory are inputs to the freezer. The GPU batch file gives the exact architecture invocation. The public verifier checks only aggregate and commitments.

~~~sh
python3.11 -B scripts/replay_inputs/retrosheet_frozen_reader_comparison/verify_public.py
~~~
