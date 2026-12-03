# E663 candidate owner and worker interface

## Source and authorization

The independently owned source emits the E654-style token-only schema and supplies pinned `stage`, `scope_gate`, `load_worker` and separate owner-only `load_owner`. The exact paths and external digests remain to be assembled. The source study is E663, domain `kam-e663-family-source-v1`, with source and owner contracts tied to the prospective and registration hashes. Worker role rows are ordered family × recipient layout × mirror × query × world and carry only `family,layout,mirror,query,world,tokens`. Source receipt binds family/roster, prompt, authorization, commissioning grade when applicable, role, and independent prior-source exclusions. The numerical worker does not read actual labels. Target and control roles are minted and stored owner-side. Baseline-only commissioning precedes any assessment wire.

## Physical packet

Use owner-mode 0600 and a fixed uncompressed ZIP of non-object NPY arrays. Array dtypes and field order are independently validated prior to opening the owner key.

| Role | Field | Shape | Dtype |
| --- | --- | --- | --- |
| Commissioning | raw_words | 1 × 64 × 2 × 2 × 2 × 2 × 2 | <u2 |
| Assessment | raw_words | 9 × 128 × 2 × 2 × 2 × 2 × 2 | <u2 |
| Assessment | weighted_words | T × 2 × 2 × 2 × 2 | <u2 |
| Assessment | support_indptr | 257 | <i8 |
| Assessment | denominator_exponent | 256 | <u2 |
| Assessment | basis_membership | T × 32 | u1 |

The score axes for raw are arm, family, recipient layout, mirror, query, world, ascending menu token ID. Raw arms are `baseline`, then `early-quarter`, `early-half`, `early-three-quarters`, `early-unit`, and the corresponding four `late-*` arms. Weighted supports are ordered by family then recipient layout, and within each block by smallest generating basis index. Their inner axes agree exactly with raw after removing arm, family and layout. Each of the 256 assessments blocks is nonempty and taken from that family's menu-occupied band only. Candidate token IDs are source-bound, and the compact logit values are the original finite BF16 words, little endian. Do not cast to floating when verifying stored weighted values.

Each bitmap marks exactly the basis states merged into this complete represented B8 support, low-order bits first. Index 0 denotes carry. Indices 1…b denote basis weights 2^−i. No bit beyond b can be set. Bitmaps are nonempty and disjoint, together equal to the full set 0…b in each block. Their minimum basis indices are strictly increasing. For b=0 the unique weight is one and the single bitmap contains only bit 0. The exact weight numerator of a group is `[0 in group] + sum(2^(b−i) for i in group, i>0)`; the shared denominator is 2^b. Maximum compact payload under T≤5,472 is below 512 KiB.

Let U(w) decode a finite BF16 score into a signed integer in units of 2^−133. The exact weighted no-label margin of any view is
```text
sum_s N_s · [U(word_s,lower_token) − U(word_s,higher_token)] / 2^(133+b).
```
Use the owner sign only after the complete score, manifest, plan and receipt validation. Retain b exactly. To bootstrap, put all dyadic scores on a shared power-of-two denominator after computing these exact sums, then divide family averages and quantile interpolation exactly. Keep the centered scalars and rational widths private. The safe result exposes bounded aggregate statistics only.

## Pre-score, score and stop receipts

Pre-score technical receipt binds study, exact combined stage, prospect, independent source, role authorization, E644 and E659/E662 prior evidence, fresh stock model/runtime identity, raw token and row order hashes, band indices, axis order, geometry mask, and the status of original and weighted invariants. It records exact stratified denominators/counters, outward guard summaries, b/support histograms, before/after merge counts, state membership and issued-word commitments, final B8 plan, observed phase timings and live projected budget. It contains no hidden states, owner answers, score vectors, raw text or tokens. Witness arguments for on-demand state generation and exact numbers stay with owner custody. Weighted state geometry is part of the pre-output receipt and cannot be selected after scoring.

The compact score seal binds fresh role, raw and weighted arrays, byte count, schema, technical SHA and exact work counters. A stop receipt reports a bounded phase and category before role scores instead of a partial packet. Owner grade verifies every expected field and its exact source ancestry before using `load_owner`. Admission is contingent on an independent assembly review. No runner, native role materializer, or owner grader ships at this prospect checkpoint.
