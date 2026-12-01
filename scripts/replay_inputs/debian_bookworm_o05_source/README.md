# Debian Bookworm O05 source qualification

The signed Bookworm index pair passed the fixed single-block source gate for the O05 Sid publication interval. The cap was 19,000,000 HTTP response header and body bytes. Both exact Bookworm SHA-256 and signed sizes verified, and all four cached Sid projections reproduced from their signed compressed inputs.

The role gate requires 43 distinct-family target and sham pairs after excluding the observed fit and development families and the retained O01/O07 role witness. The exact capacity was 232. O05 also had 878 allowable stable auxiliary families after excluding all previously protected roles and the deterministic O05 role assignment. The floor was 128. Adding Bookworm upstream identities coalesced the retained O01/O07 groups from 462 to 460, so a joint comparison needs to reselect those witnesses.

For a local check of the sealed aggregate, dependency pins, source archives, decision arithmetic, and bounded transfer ledger, run the following from the repository root.

```bash
python3 scripts/replay_inputs/debian_bookworm_o05_source/verify_receipt.py
python3 scripts/replay_inputs/debian_bookworm_o05_source/archive/run.py --fixture
```

The exact source audit programs in `archive/` are archival copies. Their original scratch layout expects the [verified source replay](../debian_snapshot_audit/README.md), its protected fit and development receipt and inputs, the [prior six-edge audit](../debian_six_block_feasibility/README.md) and its exact archived role replay, and the two signed Bookworm objects bound by the transfer ledger. The fixture and aggregate verifier above run without those caches. The package includes source code, public publisher digests and capture metadata, counts, and aggregate-only commitments. All original catalog files, role assignments, evaluation inputs, and oracles stay outside the repository.

[Aggregate receipt](../../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-o05-source.json)
