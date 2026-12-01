# E160 AdamW coordinate sensitivity during PG-19 adaptation

A function-preserving reciprocal rescaling changed how both fitted Llama-3-8B-Instruct adapters learned under native AdamW. After 64 updates, the shifted KAM adapter had 0.01740 nats lower held PG-19 loss per target than its native reference. The paired 95% interval was [−0.01891, −0.01590] for shifted minus reference. The continued dot adapter reached lower absolute PG-19 loss in every paired seed, including after its own rescaling.

| Held PG-19 contrast in nats per target | Mean | Paired 95% interval | Three seed changes |
| --- | ---: | --- | --- |
| KAM, shifted native minus reference | −0.017397 | [−0.018911, −0.015901] | −0.016284, −0.018430, −0.017478 |
| Dot, shifted native minus reference | −0.011009 | [−0.012672, −0.009325] | −0.012235, −0.011019, −0.009774 |
| KAM minus dot difference in these effects | −0.006388 | [−0.008642, −0.003922] | −0.004048, −0.007411, −0.007705 |

The KAM primary gate required an absolute effect of at least 0.01 nats per target. The secondary interaction required 0.005 nats. Both required a paired 95% interval excluding zero and effect signs agreeing in at least two seeds. Both passed. The interval uses 8,192 crossed bootstrap draws over the same 96 books and three paired fit seeds. These are finite-budget results from one backbone and one PG-19 panel. [Held aggregate](receipts/held-aggregate.json) · [Frozen gates](source/stage-v1/protocol.json)

## Absolute performance and retention

| Reader at evaluation | PG-19 NLL | PG-19 perplexity | PG-19 token accuracy | Original Wiki/code NLL |
| --- | ---: | ---: | ---: | ---: |
| Untouched Llama | 2.72349 | 15.233 | 45.937% | 1.98237 |
| Frozen KAM refit | 2.62435 | 13.796 | 45.953% | 1.82305 |
| KAM native reference | 2.60310 | 13.506 | 46.307% | 1.82368 |
| KAM shifted native | 2.58570 | 13.273 | 46.487% | 1.82232 |
| Frozen dot refit | 2.62896 | 13.859 | 46.054% | 1.69780 |
| Dot native reference | 2.55654 | 12.891 | 46.661% | 1.74918 |
| Dot shifted native | 2.54553 | 12.750 | 46.736% | 1.81679 |

Adapter figures are three-seed means. Perplexity is the exponential of mean NLL. Both canonical-coordinate continuations reproduced their own native reference row. KAM's original-domain loss changed by +0.00063 (native reference) and −0.00073 (shifted native) relative to frozen. Dot's increased by +0.05139 and +0.11899 as its PG-19 improvement was larger. The 32-window retention panel used 16 original held Wiki windows and 16 original held code windows. These changes are descriptive and compare runs at different realized amounts of new-domain learning. [Held and retention receipt](receipts/held-aggregate.json)

## Mechanistic controls

Each treatment inherited the matching 256-step refit weights, nonzero AdamW moments, and step counters. Each trainable stack had 2,162,688 parameters. The shifted path multiplied KAM expert values or dot output projection weights by four and divided the corresponding adapter readout by four. The live parameter and moment representations were transported consistently. All treatments used the same clipping basis, schedule, 64 training batches of four 512-target windows per seed, base weights, and objective. The 0.5 forward-KL term was evaluated at the frozen rotating quarter-token phase. The diagnostic keeps a common numerical learning rate while native AdamW makes different realized moves in the two parameterizations. [Exact source and provenance](source/stage-v1/DESIGN.md)

- Before continuation, generated and development probe logits and ordered KAM routes were bitwise equal across cells. Both canonical-coordinate controls reproduced unscaled weights and AdamW state and all recorded logits, routes and ties at ages 0, 1, 4, 16, 32 and 64. The held audit compared raw BF16 gold-token logits at every position, raw full-vocabulary BF16 logits at first and last positions, and all recorded ordered route IDs and boundary ties. Both controls matched exactly in every seed. [Fit projection](receipts/fit-public-projection.json) · [Held receipt](receipts/held-aggregate.json)
- Shifted native's first displacement in the shared coordinate system had 3.00–3.31× the reference L2 norm in KAM and 2.54–2.64× in dot. Its cosine with the reference move ranged from 0.865–0.902 and 0.821–0.830, respectively. The diagnostic rescaled the shifted move to the reference norm within 3.3×10⁻⁸ relative error. On one reserved 512-target development window per seed, reference and matched-norm shifted moves changed mean loss by +0.00067 and +0.00074 nats for KAM, and −0.00043 and +0.00029 for dot. This single-step probe shows that both size and direction changed. A norm-matched continuation was outside this experiment. [Fit projection](receipts/fit-public-projection.json)
- Both reference paths passed development competence before the held job opened its inputs. Mean development NLL fell by 0.01821 for KAM and 0.06217 nats for dot. On those same development books at age 64, the KAM shifted-native read set differed from reference in 43.60–47.45% of captured rows across seeds. That post-update census does not attribute the loss effect to route membership. [Fit projection](receipts/fit-public-projection.json)

## Provenance and replay

The PG-19 phases contained 256 fit windows from 95 books, 24 development books and 96 held books. Their normalized book identities and exact windows were pairwise disjoint. Six known PG-19 source interval sets were excluded and the source audit found zero exact scored windows in three attested original training tapes. Five held books had zero recorded prior study uses, nine had one and 82 had two. The disjointness attestations cover these specific source logs and exact intervals. Broader Llama pretraining overlap was unmeasured. [Source preparation](source/stage-v1/source-preparation-counts.json) · [Independent six-anchor and training-tape preflight](receipts/remote-anchor-preflight.jsonl)

Three fit tasks completed on one HPG Joel RTX PRO 6000 each. Slurm's displayed array task IDs were `53732166_0`, `_1` and `_2`. The fit process wrote raw job IDs `53732368_0`, `53733038_1` and `53732166_2`; the scheduler mapping confirms zero array-task restarts. Held scorer `53734097` finished the numeric summaries before a NumPy Boolean serialization failure. Retry `53735273` used the same sealed checkpoints, panels and inference. It changed only Boolean conversion and serialization before file creation and matched every one of the 31 numeric checkpoint summaries and the complete contrast fields. The repaired scorer completed in 2:18. The five one-GPU tasks used 16 minutes and 15 seconds of allocation time in total. [Scheduler accounting](receipts/accounting.txt) · [Slurm ID mapping](receipts/slurm-raw-index-mapping.txt) · [Retry audit](receipts/retry-audit.json) · [Writer fixture](receipts/held-writer-fixture-v2.json)

Run the portable aggregate verification from this directory.

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify.py
python3 -B verify.py --emit-summary
```

The two `source` snapshots preserve the exact submitted and repaired transport contents. The verifier rederives aggregate NLL, perplexity, per-seed contrasts, developmental eligibility and the gate decisions. Recomputing paired intervals needs the private per-book losses. Archived exact-layer fingerprints and the read-only fit projection authenticate the recorded comparisons. Repeating full fitting requires independently authorized access to the pinned Llama model, six exact step-256 trajectory snapshots, prior source manifests and tapes, and publisher assets. The generated CPU fixture commands and registered Slurm invocations are in the staged instructions. This package carries source, aggregate receipts and commitments. [Staged instructions](source/stage-v1/STAGE_README.md) · [Source transport validation](receipts/source-transport-audit.json)
