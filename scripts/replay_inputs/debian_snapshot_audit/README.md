# Signed Debian Snapshot audit replay

The replay covers the signed `contrib` feasibility pilot, the signed `main` source qualification, and the separate fit and development input audit. The `main` source qualification includes evaluation-window capacity counts and the group-disjoint sham sensitivity. The materializer uses the evaluation archive only to reconstruct source-group exclusions. Its inputs and oracle streams cover fit and development only.

## Run the replay

Use Python 3 with `lzma` and SQLite support, Node.js with WebCrypto, and `curl`. The original run used Python 3.9.6, Node.js 26.13.1, and zlib 1.2.12. The replay uses the official OpenPGP.js 6.3.3 release bundle, with the tarball and executable module pinned in `pins.json`.

    python3 scripts/replay_inputs/debian_snapshot_audit/verify_public_scope.py
    python3 scripts/replay_kam_debian_snapshot.py /tmp/kam-debian-auth-replay --through authentication
    python3 scripts/replay_kam_debian_snapshot.py /tmp/kam-debian-source-replay --through source
    python3 scripts/replay_kam_debian_snapshot.py /tmp/kam-debian-materialization-replay --through materialization

Give each invocation a new scratch directory outside the repository. The replay makes that directory private and writes program logs there. The terminal reports stage progress and the final verification status.

| Stage | Coverage | Unique compressed index bytes |
| --- | --- | ---: |
| `pilot` | Authenticate and reproduce the nine-import `contrib` feasibility pilot | 3,087,300 declared bytes across 54 files |
| `authentication` | Authenticate 46 `main` release envelopes and reproduce all index pins and the byte budget | 0 |
| `early` | Check the first five `main` evaluation imports and the fixed early pairing gate | 149,458,456 |
| `source` | Reproduce the full `main` capacity gates and the role-disjoint witness sensitivity | 618,626,900 |
| `materialization` | Reproduce the source audit, then materialize and independently replay fit and development | 618,626,900 |

The signed index byte limits apply before fetching bulk indexes. The `main` run deduplicates by SHA-256, authorizes chunks under the original 900,000,000-byte cap, and requires the early source pairing gate before the remaining fetches. The files are historical metadata. Package installation and model execution are outside this protocol.

An optional `--cache-root /path/to/cache` reads previously verified objects for the selected track while using a fresh output directory. For a prior replay, point it at that replay’s `main` or `pilot` folder. A main cache has `keys/`, `openpgp.min.mjs`, `snapshots/<requested-import>/<codename>/InRelease`, and `indexes/<sha256>.xz`. A pilot cache stores the signed `contrib` indexes under the matching snapshot directory, with slashes in their relative paths replaced by underscores. Cache bytes must match the public pins. The runner reads only these files and creates its own projections and result streams.

## What is pinned

The expected public receipts and SHA-256 digests are recorded in `pins.json`. The original archive scripts and plans under `archive/` preserve their reference bytes. The entrypoint replaces the two hard-coded pilot imports and the materialization source root in its temporary execution copies. The original pilot retrieval code also referred to an initial scratch preflight. The entrypoint reconstructs that dependency from the already published effective import and exact signed envelope pins.

The public effective archive import, signed Release Date, signing fingerprints, signed index sizes, and SHA-256 hashes are checked before index use. The effective import is the Snapshot capture time. Signed Release Date is the Debian suite index clock. The Version string carries the exact assertion in that archive state. The audit uses adjacent sampled weekly states.

The entrypoint compares the replayed source and sensitivity counts and gates before rehydrating the published reference source receipts for the materializer’s original identity checks. It compares the resulting fit and development streams by canonical decompressed JSONL SHA-256 and row counts. This preserves exact stream comparison across gzip implementations. The original compressed-stream and code commitments remain available in the aggregate receipts.

The publication bundle contains signed metadata pins, plans and source code, aggregate decisions, and stream commitments. The independent scope check validates all three public receipt shapes and the archived program inventory. The generated natural input, oracle, projection, and index files stay in the private replay scratch directory.

[Debian Snapshot](https://snapshot.debian.org/) · [Archive signing keys](https://ftp-master.debian.org/keys.html) · [Debian package control fields](https://www.debian.org/doc/debian-policy/ch-controlfields.html)
