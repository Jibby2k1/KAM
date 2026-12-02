# Two matching response pins for the official CRAN publish log

Two direct independent HEAD requests returned the same strong ETag, timezone-aware transport Last-Modified and **2,340,748-byte** identity representation. Both omitted optional Content-Type. The frozen recheck separates missing MIME from duplicate or invalid MIME and rejects weak identity, ambiguous lengths and changed representation pins.

The [earlier strict MIME stop](../cran_action_head_scout/README.md) remains intact. The new success establishes a matching representation candidate at header level only. There were zero body requests, body bytes, native records and qualified temporal pairs. Release timing still depends on native action semantics, clock representation and exact retained version membership. [R Core route](https://svn.r-project.org/R/trunk/src/library/tools/R/CRANtools.R#L776) · [Publish-action semantics](https://cran.r-project.org/web/packages/repo.data/refman/repo.data.html#cran_actions)

Run `python3 -B fixture_e296.py | cmp - generated-verification-safe.json` to replay two positive framing cases, fourteen invalid headers and five failed pair controls without network access. [Prospective protocol](PROSPECTIVE_E296.md) · [Native HEAD receipt](native-heads-safe.json) · [Checksums](SHA256SUMS)
