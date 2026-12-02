# CRAN bulk retained-version membership

The official aggregate current and archive metadata passed the fixed repeated HEAD/GET identity and inert schema checks. The current catalog supplied 25,898 source filenames. The archive supplied 184,421 filename row names across 28,664 groups, with 12 invalid or incomplete groups excluded. The projector decoded only filename rows and structural metadata. It used no filesystem times, users, source code archives, or publication logs. [R Core aggregate schema](https://cran.r-project.org/doc/manuals/r-devel/packages/tools/refman/tools.html#CRANtools) · [Official aggregate routes](https://svn.r-project.org/R/trunk/src/library/tools/R/CRANtools.R#L264)

After reserving all 27 previous package names and their 23 whole two-letter name groups, 13,468 packages in 564 groups retained one current version and at least two distinct archived raw versions with no numeric rank collision. The frozen name-only hash policy selected 32 development and 32 held source groups, with 226 and 213 archived versions respectively plus 32 current identities per role. All eight prior E302 direct comparisons and all four new independently double-read direct comparisons agreed exactly with the aggregate raw membership. A conservative name group still need not be a distinct upstream maintainer lineage. The result qualifies retained membership in this source snapshot. There is no publication clock, cutoff label, model result, or evaluation wire.

The observed source method used 24 metadata requests including 4 HEADs, 4 bulk GETs, and 16 new direct validation GETs. Total body bytes were 12,227,124. Repeating the earlier per-package double-route protocol for all 64 representatives would use 256 GETs. This is a request-count calculation. The observed E302 direct protocol used 60 GETs and 698,398 bytes for 15 packages, so the bulk method transferred considerably more bytes than the small direct census. No latency or full direct byte cost for 64 packages was measured.

## Verify using public-safe receipts

Use Python 3.11 and check `PACKAGE.sha256`. The generated fixtures run without network, metadata bodies or source rows.

```sh
python3 -B fixture_heads_e305.py | cmp - generated-heads-safe.json
python3 -B fixture_bulk_e305.py | cmp - generated-bulk-safe.json
python3 -B verify_safe_e305.py \
  --head native-head-safe.json \
  --outcome native-bulk-membership-safe.json | cmp - verification-safe.json
```

The archived native runner needs the exact prior private source reservations and nonexported direct controls. Its two bulk objects are mutable publisher files, so replays additionally require the exact strong validators and representations retained in the original heads. No original native rows, names, versions, timestamps, or private direct control rows are in this package.
