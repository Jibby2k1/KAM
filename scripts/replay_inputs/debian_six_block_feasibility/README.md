# Debian six-block source feasibility

The locked plan uses alternating publication edges 1, 3, 5, 7, 9, and 11. It requires more than 256 source cases with globally unique target and sham families, coverage in every block, and 128 stable auxiliary families per block with no family used in another block. The fit and development exclusion covers writer context, auxiliary prefill, and visible suffix.

The exact role ceiling is 293. The maximum matching and its feasible integer vertex and odd-set dual agree. Its deterministic witness covers all six blocks and has counts 94, 13, 46, 137, 1, and 2. The auxiliary gate fails. Across the six blocks only 408 groups remain after the frozen exclusions, and all 63 Hall subset checks plus an exact allocation certify a uniform ceiling of 68 stable auxiliary families per block. The reference decision remains a source-only failure.

The six pairs have distinct Sid capture endpoints and signed publication dates. Three Trixie control envelopes contribute overlapping reference evidence. Treating shared control envelopes as dependency links produces components of five blocks and one block. The six-pair interpretation therefore conditions on the observed stable control evidence.

## Replay the frozen checks

First complete the [verified private Debian replay](../debian_snapshot_audit/README.md) through materialization. Use a local Python 3.11 or newer runtime with NetworkX 3.6.1. The verifier checks the stock integer matching implementation against its archived source hash before extracting and independently checking a dual certificate.

    PYTHONHASHSEED=0 python3 scripts/audit_kam_debian_six_block_source.py /tmp/kam-debian-replay /tmp/kam-debian-six-block-verification.json

The command checks the replay seal and program bytes, reproduces the source-family gates and both allocation commitments, and writes a new aggregate verification receipt. It consumes the signed catalog projections already present in the replay. The evaluation-period calculations end at opaque catalog equality, family-pair availability, and stable-bank counts. The public package contains the locked plan, aggregate receipt, and verifier.

[Immutable six-edge receipt](../../../results/general_benchmarks_evidence_loss/ld-debian-six-block-source-feasibility.json)
