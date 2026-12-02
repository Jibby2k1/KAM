# E180 source-only reconstruction

The original author development asset yielded 4,867 exact-normalized
passages. The original 1,214-passage qualification and both 384-passage
E171/E177 source lists reproduced their commitments. None overlapped
the original E164 normalized test set. The remaining 446 qualified
groups underwent one locked size/shape intervention. No model scores
were opened.

The fixed three-neighbor-per-side geometry admitted 273 groups. Of
the remaining groups, 52 lacked complete older geometry around the
real center and 121 lacked any disjoint same-bin sham neighborhood.
The locked hash sample enrolled 256. Its two key regimes contain 229
single-token centers and 27 two-token centers and 283 target subtokens.
The six inference modes will share 33 B8 batches each.

The independent verifier checks the 2×2 role mapping, cardinality,
contiguous per-center geometry, exact old-key sets and physical
causality for every preserved target predecessor. This source check
does not attest semantic neutrality of the matched non-target
neighborhood. Matching center distance bins and key counts also
leaves a within-bin distance difference and natural adjacency changes.

Rebuild from the already pinned author development, original E164 test,
and earlier source registry/role files using `build_source.py --help`.
The builder reads no checkpoint or result files. It leaves blind
inference and guarded scorer roles in physically separate directories.
Run `verify_source.py --source PRIVATE_SOURCE --output NEW_SAFE_AUDIT`
to reproduce the count-only geometry audit. Run it with no source
argument for the generated shape and negative fixtures.

The GPU source bundle is separate, with its own pinned execution and
three numerical gates. Private source arrays, row identities, prior
source group lists and scorer roles remain outside this replay package.
