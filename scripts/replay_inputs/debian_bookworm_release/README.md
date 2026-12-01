# Bookworm Release-only preflight

The plan freezes the cached Sid O05 captures at 2026-04-03 20:32:37 UTC and 2026-04-10 20:29:10 UTC. Both exact captures authenticate the same Bookworm Release envelope and the same signed amd64 Packages and Sources index identities. Neither index identity nor the envelope is reused by the five retained Trixie control blocks.

Both endpoints verify the official Debian 12 and Debian 13 automatic archive keys and the Debian 12 stable release key. The scope records the published primary fingerprints and exact metadata hashes. The transfer accounts for two Release discovery responses, one shared signed envelope, and one official release public key. The total is 154,354 HTTP response bytes under the frozen 1,000,000-byte cap. The two Bookworm indexes declare 18,287,080 marginal bytes. The Sid indexes are already cached. The complete proposed signed index scope is 193,266,920 bytes, leaving 73,183,080 bytes under the conservative budget.

    python3 scripts/replay_inputs/debian_bookworm_release/verify_receipt.py

The aggregate verifier checks immutable receipt digests, exact retained control identities, and deduplicated signed cost arithmetic. The six-block metadata schedule qualifies for a later source check. Exact selected control Version membership, role and auxiliary-bank capacity, and the Bookworm codec tag remain separate gates. Debian publication infrastructure is common across the control codenames and remains part of the scope.

[Metadata-only aggregate](../../../results/general_benchmarks_evidence_loss/ld-debian-bookworm-release-preflight.json) · [Official Debian archive signing keys](https://ftp-master.debian.org/keys.html)
