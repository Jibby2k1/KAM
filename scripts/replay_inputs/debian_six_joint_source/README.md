# Debian six-block joint source qualification

The locked plan jointly qualifies O01, O05 with Bookworm, O07, P1, P2, and R2. It requires at least 43 target–sham pairs and 128 stable auxiliary families per block with a single use of each coalesced family across the 18 role and block slots. The source audit uses exact signed `main` `amd64` Version and Source fields. Each alternate control must keep its selected exact Version at both endpoints. The six blocks use 12 distinct Sid captures and signed publication dates and have disjoint alternate control envelope and index identities.

The source gate passed. The exact balanced ceiling is 128 role pairs per block while retaining 128 auxiliary families per block. The witness supplies 768 role pairs and 768 auxiliary families using 2,304 families globally. A block's two roles share one family pool. P1 supplies 256 genuine changed families, so no balanced assignment can exceed 128 pairs per block. All 262,143 nonempty Hall subsets were checked, and a separate max-flow construction verified both the registered witness and the exact balanced witness. Exact aggregate maximizing over uneven block counts was outside the primary decision.

The audit kept every old fit and development observation family protected under the expanded grouping. The original scope retains its archived result. The sixteen authorized new objects total 174,979,840 signed compressed bytes. The counted response headers and bodies total 175,006,729 bytes. All 36 selected signed index objects were rehashed before the audit. The public artifacts contain the source program, authenticated publisher pins, allocation digests, and aggregate counts. Actual family assignments, catalog files, synopses, queries, and oracles stay outside the repository.

## Verify the aggregate

Run the independent receipt check from the repository root. It requires no raw catalog or fit/development files and makes no network calls.

```bash
python3 scripts/replay_inputs/debian_six_joint_source/verify_public.py
```

The exact source audit programs in `archive/` preserve their original scratch-layout contract. A full recomputation uses Python 3.11 with NetworkX 3.6.1, the [verified original source replay](../debian_snapshot_audit/README.md) through fit/development materialization, and the exact original opaque role-replay helper archived in the [Bookworm O05 package](../debian_bookworm_o05_source/README.md). The prior O05 Bookworm receipt pins its two already acquired objects. The six-block plan pins all 16 later objects and their original authorized publisher routes. The network-free generated Hall fixture runs with `python3.11 -B archive/qualify.py --fixture` in this directory.

[Aggregate source qualification](../../../results/general_benchmarks_evidence_loss/ld-debian-six-joint-source-qualification.json)

## Re-coalesced groups and mixed typed wire

The independent fit/development rejoin found five shared components after applying all six blocks' upstream source metadata. The expanded grouping contains 4,526 fit families and 4,745 development families, with a protected union of 9,266. All 9,266 remain excluded from the six-block witness. Any fit and development exercise under the new scope needs a fresh disjoint split seal before it uses the expanded grouping. The archived split retains its original scope and results.

The five shared components appear in 101 fit cases as background and in 150 development cases. Among the development cases, 143 involve background only. One shared component appears in a direct role in seven development cases, four as the target and its alternate and three as the sham. If the old fit inputs are held fixed, a row-only purge removes all 150 affected development cases and keeps 778 cases across all four blocks. A fresh materialization should audit the full family union across target, alternate, sham, prefill, and suffix before sealing the splits. [Count-only comparison impact](protected-comparison-impact.json)

A separate generated fixture runs the five-view writer envelope with both Bookworm and Trixie alternatives. Both same-name alternate values coexist, the Sid query stays exact, and all 160 views reproduce the expected typed state under the fixed observation and retained-byte budgets. The fixture only uses generated values.

```bash
PYTHONPATH=scripts/replay_inputs/debian_revision_bounded_codec:scripts/replay_inputs/debian_revision_delete_v2:scripts/replay_inputs/debian_revision_bookworm \
  python3.11 -B scripts/replay_inputs/debian_six_joint_source/check_mixed_bookworm_views.py "$NEW_RECEIPT"
```

[Generated wire receipt](../../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-five-view-wire-smoke.json)
