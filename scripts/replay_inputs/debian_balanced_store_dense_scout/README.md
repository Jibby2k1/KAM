# Frozen GTR on opposing role queries

Two authored queries with different source-associated identities shared the same visible store at each cutoff. A pair succeeded only when both queries recovered their own associated identity at rank one at both dates. All arms used the same frozen signed metadata profiles. There were no training updates.

| Development block | Metadata lexical | GTR cosine | Equal rank fusion |
| --- | ---: | ---: | ---: |
| Discovery | 21/81 | 58/81 | 42/81 |
| Later, family-purged | 35/80 | 51/80 | 39/80 |

Relative to lexical, GTR gained 45.7 points on discovery and 20.0 on the later block. The gain was 25.7 points smaller on the later block. Cue-invariant controls returned identical rank lists across opposing queries and zero strict rank-one events. The exact typed control passed every opposing pair and all 40 unchanged direct controls. GTR recovered 17 and 14 of the two 20-case unchanged panels at rank one, compared with 11 and 15 for lexical.

The Mac GPU encoded 4,405 distinct candidate texts in 25.0 seconds. Warm batch-one medians across four cutoffs ranged from 0.25 to 0.50 ms for lexical, 15.5 to 35.9 ms for GTR and 14.1 to 17.3 ms for fusion. These local measurements use 12 timed requests per cutoff. The results measure source-associated identity, and independent semantic uniqueness remains unreviewed.

```sh
python3.11 -B scripts/replay_inputs/debian_balanced_store_dense_scout/verify_public.py
```

The archive includes the prospective and execution locks, exact runner, CPU readiness check, GPU rank commitment and byte-exact scorer verification. An authorized exact score replay needs the original sealed private input and rank projections. No raw candidates, query text, identifiers, rank rows or embeddings are included.

[Aggregate and timing](../../../results/general_benchmarks_evidence_loss/ld-debian-balanced-store-dense-scout.json) · [Frozen CPU reference](../debian_store_balanced_role_rerender/README.md)
