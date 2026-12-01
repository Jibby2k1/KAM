# E177 · Restore the distant word without the rest of the passage

Restoring the one or two attention keys that carry the exact earlier target word recovers **23.39% [19.60%, 27.26%]** of untouched Llama’s full-context word log-loss benefit on **384** fresh author-development LAMBADA passage components. The matched non-target span recovers **0.18% [−0.61%, 0.97%]**. Exact final-word accuracy rises from **3.39% to 8.33%**, while full context gives **73.96%**. The target word helps and leaves most of the full-context advantage unexplained. [Prespecified protocol](source/PROTOCOL.md) · [Aggregate and intervals](receipts/aggregate.json)

| Reader | Full accuracy | Last 32 accuracy | Last 32 + target | Last 32 + sham | Full word perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untouched Llama | 73.96% | 3.39% | 8.33% | 2.86% | 2.719 |
| KAM, three fits | 72.66% | 2.86% | 6.86% | 2.95% | 3.099 |
| Dot, three fits | 71.70% | 2.60% | 5.38% | 2.52% | 3.385 |

| Paired effect in nats per final word | Untouched Llama | KAM | Dot |
| --- | ---: | ---: | ---: |
| Last 32 minus full | 7.76768 | 7.30072 | 7.25095 |
| Last 32 minus target add-back | 1.81664 | 1.70308 | 1.54983 |
| Sham minus target add-back | 1.80274 | 1.69591 | 1.52365 |
| Target add-back minus full | 5.95104 | 5.59764 | 5.70112 |
| Recovered fraction | 23.39% | 23.33% | 21.37% |

For untouched Llama, the last-32 minus full log-loss gap is **7.768 [7.373, 8.160]** nats/word. Recovery relative to local is **1.817 [1.487, 2.168]**, and target-specific recovery relative to sham is **1.803 [1.482, 2.148]**. The remaining loss versus full is **5.951 [5.604, 6.278]**. All bounds and the intact accuracy meet the frozen base-model gate.

The descriptive KAM-minus-dot interaction on target-specific recovery is **+0.17226 [0.12080, 0.22789]** nats/word, positive in all three paired fits. KAM gains about **1.04** additional accuracy points from target versus sham relative to dot, with a paired **[−0.52, +2.69]** interval. The primary test addresses sufficiency in untouched Llama. The adapter interaction addresses loss sensitivity to an oracle-supplied key on the selected passages. Exact occurrence selection and restricted attention use different information from practical evidence retrieval.

## Scope and execution

The fresh roster excludes all 384 passage components used by E171 and all 5,153 normalized E164 passages. It comes from the same authors’ development distribution as E171, with unknown book-level overlap. Every row contains a qualified distant literal target and a non-target span matched in width and distance bucket. The four branches make all other input choices identical. The query and key positions, the last 32 context tokens, and causally available teacher-forced target subtokens stay fixed. The native sham can carry meaningful evidence. [Source geometry and overlap audit](source/README.md)

The seven fixed checkpoints each pass generated exact masked-key mutation invariance, an enabled-key positive control, finite internal behavior, fixed-position geometry, and pad and future-key isolation. Admission uses the actual RTX path, with a registered all-in projection of 342 seconds and observed reserved-device peak under 16 GiB. Model job **53738527** completes in **2:59** on one Joel RTX PRO 6000. CPU grader **53739390** completes in **0:06** on UF DSI after all protected scores are sealed. The grading key stays in private custody. This experiment uses a dense causal attention implementation and the same physical carriers. Its timing measures experimental throughput. [Scheduler accounting](receipts/slurm-accounting.txt) · [Generated GPU admission](receipts/timing-admission.json)

The first grader snapshot omitted the requested normalized sham fraction. The reporting revision, checked on generated data before unblinding, emits that fraction from the same paired draws and makes the remaining gap direction explicit. The primary protocol, model inputs, output seal and primary gates are unchanged. Independent generated replay verifies the paired arithmetic and actual model masks. The public packet retains both grader snapshots and excludes native token rows and per-example scores. [Independent generated check](generated-independent-check/README.md)

## Verify

```bash
shasum -a 256 -c SHA256SUMS
python3 -B verify_public.py
```

The archive verifies score summaries, frozen decisions, checkpoints and coverage receipts. Repeating model scoring and the grouped intervals requires authorized access to the pinned model, adapters and blinded native data.
