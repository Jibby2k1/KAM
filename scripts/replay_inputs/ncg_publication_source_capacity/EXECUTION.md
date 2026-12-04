# NCG source-only execution

The [prospect](PROSPECT.md) and [source lock](SOURCE_LOCK.json) bind the publisher-train allowlist. The only completed checks use published Git metadata and invented content. An actual run needs independently authenticated, edition-specific rights evidence before the first source request. The rights JSON carries the result of that determination. Its signature does not establish rights by itself.

## Local no-network check

Run from this scratch directory with Python 3.9 or later. The fixture uses no internet and no corpus objects. It checks the real public metadata allowlist, an invented HTTPS transport, exact custody and cache replay, both documented offset profiles, strict numeric typing, historical closure and the prespecified 24-triad decision.

    PYTHONDONTWRITEBYTECODE=1 python3 -B fixture_ncg.py

## Owner source acquisition

The following command is for an independently authorized owner run. The exact pinned prospect is **fd06bae290bb1a9d1fd91746c3d773bf65f4796da6f1e09159acac684311291c**. The source-lock pin is **11f0a981138543f8894e1b21e38d9cb558f7b66c8dcb39eebae613f7acaf1faa**.

    python3 -B acquire_ncg.py --metadata "$SOURCE_LOCK_DIR" --protocol "$PROSPECT" \
      --protocol-sha256 "$PROSPECT_SHA" --lock-sha256 "$SOURCE_LOCK_SHA" \
      --rights "$RIGHTS" --rights-sha256 "$RIGHTS_SHA" --owner-root "$OWNER_SNAPSHOT" --jobs 4

The metadata directory supplies exactly the three named lock artifacts. The source owner root is an absolute, canonical path within an owner-controlled directory. Only regular mode-0600 leaves inside mode-0700 directories are accepted. The executable verifies the rights file’s independent SHA-256 and custody. It expects study **kam-ncg-publisher-train-source-only-v1-rights-admission-v1**, the exact protocol and lock digests under **protocol_sha256** and **lock_sha256**, **allowlisted_internal_census** equal to true, and the independently adjudicated **annotation_terms_basis** and **processed_text_terms_basis** strings. An interrupted population can reuse verified leaves. An existing complete snapshot is immutable. A process crash that leaves a lease or temporary file requires separate owner recovery or a new tree.

The output is an aggregate acquisition receipt on stdout. Record **snapshot_sha256** independently before use. The private file **snapshot.private.json** contains leaf paths and file hashes, and stays in the snapshot. The same command with **--verify-only** rechecks an already complete snapshot using local bytes and makes no publisher requests. The transport restricts concurrency to four outstanding leaf requests and tries each leaf at most three times for transient failures. Its response verification checks original byte size and Git blob fingerprint before publication.

## Offline source audit and capacity

The census performs no networking. It rechecks the sealed snapshot and its per-file bytes, then verifies the private identity and history envelopes. Add **--syntax-only** to scan registered coordinates and graph serialization without loading either projection or reporting capacity.

    python3 -B ncg_source_census.py --metadata "$SOURCE_LOCK_DIR" --protocol "$PROSPECT" \
      --protocol-sha256 "$PROSPECT_SHA" --lock-sha256 "$SOURCE_LOCK_SHA" \
      --rights "$RIGHTS" --rights-sha256 "$RIGHTS_SHA" --owner-root "$OWNER_SNAPSHOT" \
      --snapshot-sha256 "$SNAPSHOT_SHA" --identities "$WORK_IDENTITIES" --identities-sha256 "$IDENTITIES_SHA" \
      --history "$HISTORY" --history-sha256 "$HISTORY_SHA"

**Work identity input.** The study is **kam-ncg-publisher-train-source-only-v1-work-identities-v1**. Its top-level keys are **study**, **protocol_sha256**, **lock_sha256**, **sources**, and **papers**. Sources map an authenticated metadata packet label to its SHA-256. Papers are keyed by every exact locked directory. Each record contains **status** (resolved, unavailable or conflict), **rights** (admitted or unavailable), **canonical** (one pair of typed namespace and ID, or null), **aliases** (distinct typed pairs), **title** (publisher-verified Unicode string, or null), and **metadata_sha256** (exact source packet pin, or null for unresolved). A resolved record carries the exact locked hint plus the declared canonical identity as verified aliases. All duplicate records for one authenticated work use the same canonical identity. A conflicted or unresolved paper can carry only independently verified facts into graph closure. It cannot contribute a candidate.

**Historical identity input.** The study is **kam-ncg-publisher-train-source-only-v1-history-projection-v1**. Top-level keys are **study**, **protocol_sha256**, **snapshot_sha256**, **normalizer**, and **roles**. The normalizer ID is **kam-ncg-nfkc-casefold-unicode-ln-24word-owner-v1**. Roles must include **qasper**, **scifact** and **mulms**, plus **hotpotqa**, **2wikimultihopqa**, **natural_questions**, **quac**, **maven**, **wikisql** and **other_publication**. Each role contains **status** (available, partial or missing), **source_pins**, **coverage**, and **rows**. Coverage declares available, inapplicable or missing separately for **stable_id**, **title**, **ordered_body**, and **passage24**. Each row contains exactly those four fields. Stable IDs are namespaced pairs. The other fields are sorted unique SHA-256 lists computed on UTF-8 space-joined NFKC/case-folded Unicode letter/digit words under the fixed normalizer. Passage keys may be pre-intersected in owner custody against the exact verified current snapshot, keeping historical identities and their commitments together. A missing role has no rows or source pins and cannot claim availability in any namespace.

The loader treats incomplete mandatory historic scope as a stop and checks the minimum physical denominators for a purportedly complete role. Disclose missing aliases and qualifiers as coverage gaps even when a role's source population is known. Independently supplied SHA-256 pins bind exact bytes and separate the proposed metadata join from network acquisition. This scratch package supplies the interfaces and checks. Owner crosswalk and history projection producers, as well as original release syntax compatibility, remain unverified until the respective source authorities are independently reviewed.

The census output is one aggregate document. Capacity can advance only to separately registered semantic review. No model, prompt, held role, individual source value, or position is exported.
