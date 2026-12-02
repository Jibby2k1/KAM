# E351 owner handoff

E351 is a single source-only attempt over E348's complete, authenticated 64-member metadata inventory. The original compressed total is 4,525,149 bytes. Verify the source package, then run the generated capture and matching suites. No real diff, raw owner metadata inventory or live network access was used in this preparation.

```sh
shasum -a 256 -c E351_STAGE.sha256
python3 -B fixture_capture_e351.py
/Users/jibby2k1/micromamba/envs/neurobench-caiman-1.13.1/bin/python3.11 -B fixture_matching_e351.py
```

The capture suite covers transport framing, redirect and denial stops, both projector entry points, fixed-point coordinates, UTF-8 and valid XML escapes, matched state-time bounds, byte and node limits, gzip CRC/EOF/trailing stream failures, and a complete 64-object mock. The matching suite verifies cardinality and lexicographic witnesses against independent exhaustive search on 144 generated graphs plus the odd-cycle and greedy-failure fixtures. The same simulated HTTP layer drives an exact three-window positive result, a capacity-only negative and an incomplete capture stop. Pinned NetworkX 3.6.1 is already available in the named environment.

## Owner-only command if separately approved

The operator must have one separate authorization for the exact public archive GETs and use a fresh private output directory. Both E348 files are authenticated before any request. No state-object refetch, retry, redirect or source fallback is in scope.

```sh
/Users/jibby2k1/micromamba/envs/neurobench-caiman-1.13.1/bin/python3.11 -B owner_e351.py \
  --e348-safe ../osm_direct_archive_metadata_e348/owner-direct-archive-v1/aggregate.safe.json \
  --e348-inventory ../osm_direct_archive_metadata_e348/owner-direct-archive-v1/eligible-inventory.owner-only.json \
  --output owner-e351-source-v1 \
  --authorization owner-authorized-e351-exact-osm-diff-source-only
```

A complete attempt can issue exactly 64 serialized GETs with at least 126 seconds between its first and last starts. The per-request hard deadline is 30 seconds and includes streaming verification. No access after a failed object. Expat and an independent UTF-8 tokenizer each independently parse XML shape, coordinates, time, integer locators and role guards, sharing the canonical typed representation and digest format. Numeric edit time beyond the matched state clock stops. No DTD or foreign entity expansion. Temporary disk state contains sanitized projections only and is removed. The owner keeps the compressed object and projection hash receipt private, and exact candidate witness rows exist only when the registered multi-window source gate passes. Only aggregate.safe.json is shareable.

Exit 0 indicates a full authenticated capture and sufficient matched native source pairs under the original scope. Exit 2 preserves a source capacity or capture stop. Missing publisher first-appearance timing, unobserved import family structure and data outside the four windows remain outside both decisions. A future experiment with model inputs or source snippets would require its own study. Attribute any authorized publication to © OpenStreetMap contributors under the applicable ODbL terms. [OpenStreetMap Foundation copyright](https://www.openstreetmap.org/copyright)
