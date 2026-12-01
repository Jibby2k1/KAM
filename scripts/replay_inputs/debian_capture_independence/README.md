# Debian capture-independence audit

The frozen aggregate records how many supported publication pairs can use distinct signed archive captures. It also records fit and development case-dependence graphs for target and sham families, auxiliary prefill, and the visible suffix.

First make a private verified materialization replay using the [Debian replay guide](../debian_snapshot_audit/README.md). Then pass its root directory and a new aggregate receipt path to this audit.

    python3 scripts/replay_kam_debian_snapshot.py /tmp/kam-debian-replay --through materialization
    python3 scripts/audit_kam_debian_capture_dependence.py /tmp/kam-debian-replay /tmp/kam-debian-capture-verification.json

The audit verifies the replay seal and exact relocated source programs. It reads only the verified fit and development inputs to reconstruct coalesced group ownership and common-background overlap. It rebuilds the evaluation-period source matching as group pairs per block from the existing authenticated catalog. Its evaluation route ends at source-support counts and capture scheduling.

Under the registered role-disjoint witness, the maxima are three fit, two development, and five evaluation blocks. The separate six-block source construction selects one role-disjoint witness from each alternating edge of the same registered candidate match sets. It preserves the original witness and code receipt.

The public aggregate has signed capture clocks, counts, component sizes, and hashes. The scope keeps generated fit and development records in the private replay area. The capture audit writes a new aggregate verification receipt.

[Immutable source and dependency aggregate](../../../results/general_benchmarks_evidence_loss/ld-debian-capture-independence.json)
