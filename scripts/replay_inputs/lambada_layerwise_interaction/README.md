# E214 · Layerwise LAMBADA content-by-position interaction

The E214 tracer reuses 256 previously scored LAMBADA words and 283 teacher-forced target steps from E200. It records the content-by-position residual at the target predecessor coordinates of untouched Llama and the matched KAM and dot checkpoints at seed 731201. The sealed scorer reports all 7,680 original word NLL encodings and greedy records exact across ten views and the three checkpoints, and opens the semantic orientation only after both seals and parity. The output contains stage and adjacent-edge aggregates. [Frozen measurement](source/MEASUREMENT.md) · [Lock](source/LAYERWISE_LOCK.json) · [Aggregate](receipts/aggregate.json)

Layer 0 already shows nonzero interaction immediately after attention residual addition, with mean RMS **0.00017661** at the true center and **0.00017565** at the sham center. None of those words clears 0.01 there. In all six checkpoint and center combinations, the first recorded residual-stream crossing is **layer 7 ingress**, before the first adapter. The registered rule is word RMS strictly greater than 0.01 in at least 25% of the cohort. At layer 7 ingress, **134/256** true-center and **105/256** sham-center words exceed the threshold. The preceding recorded layer-3 exit shows **18/256** and **17/256**. Layers 4 through 6 were unobserved.

| Checkpoint, true center | Final norm input RMS | Final norm output RMS |
| --- | ---: | ---: |
| Untouched | 0.31948 | 0.78179 |
| KAM, seed 731201 | 0.31487 | 0.71030 |
| Dot, seed 731201 | 0.29389 | 0.62785 |

Absolute RMS increases across the final RMSNorm boundary in all six comparisons. Anchor-relative RMS differs in direction. For untouched at the true center it falls from **0.34293** to **0.32966**. The paired true-center KAM-minus-dot RMS difference is **+0.02098 [0.01572, 0.02623]** before the norm and **+0.08245 [0.07139, 0.09353]** after. The corresponding sham-center post-norm difference is **+0.06912 [0.06028, 0.07825]**. Intervals describe paired resampling of the reused words for one fixed seed pair. No activation was edited and no shared rescaling arm was run. [Independent aggregate audit](receipts/independent-aggregate-verification.json)

The immutable measurement prose misidentifies the added observation layers 14, 21 and 27 as adapter attachments. The pinned checkpoint training records put adapter hooks at **7, 15, 23 and 31**, and the stage captures before and after all four. Layers 14, 21 and 27 are additional observation boundaries. The exact native/post-hook equality checks agree with that corrected attachment list. The broad prospective note described denser tracing and a shared norm-rescaling comparison. The final measurement lock registered ten selected layers and a trace-only comparison before execution. [Original prospective note](source/PROSPECTIVE.md) · [Pinned checkpoint registry](source/checkpoints.json)

## Replay scope

The public verifier checks the exact aggregate, frozen source closure and all nested manifests, the recorded historical parity, stage/edge and checkpoint coverage, the first crossing rule, moment/energy consistency and matched point arithmetic. The independent verifier does not need hidden traces, labels, model assets or source rows. Bootstrap limits and private historical row equality are authenticated aggregate claims. Recomputing them from private data requires separately authorized custody. The hashed Python grader and separately authenticated scheduler wrapper are included. [Release commitments](RELEASE_PINS.json)

```bash
shasum -a 256 -c SHA256SUMS
python3.11 -B verify_aggregate.py --output /path/to/fresh-audit.json
```

The 65-file source closure contains the original generated CPU fixture and the original grader and inference code. Safe generated fixture replay runs with Python 3.11, NumPy, PyTorch, Transformers 5.14 and the pinned KAM library on the import path. Use the original measurement and ancestor manifest checks described in the stage replay instructions. [Generated and authorized custody replay](source/E214_REPLAY.md)

The registered scoring job **53749735** completed on Joel's RTX PRO 6000 in **2:04**. Independent CPU grading **53750414** completed on UF DSI in **0:03**. The generated timing admission measured **15.47 GiB** of peak device allocation and projected **234.28 s**. The timed inference process reported **119.25 s**. The separate receipt manifest authenticates the terminal, timing gate, scheduler accounting and exact archived CPU wrapper. [Scheduler accounting](receipts/slurm-accounting.txt) · [Independent receipt hashes](RECEIPTS.sha256)
