# CRAN broad retained-version cutoff feasibility

E307 reproduced the exact E305 complete retained roster and role commitments before consulting the E299 official CRAN action representation. The 32 development and 32 held source groups stayed fixed. Every one of the 503 exact retained package-version keys joined one usable direct publish observation. No file modification times, native user values, individual cases or benchmark labels were used or emitted. [R Core current and archive metadata](https://svn.r-project.org/R/trunk/src/library/tools/R/CRANtools.R#L264) · [R Core action source](https://svn.r-project.org/R/trunk/src/library/tools/R/CRANtools.R#L776)

| Source role | Changed | Controlled stable | Unchanged without later higher version | Unresolved | Certified first / second cutoff |
|---|---:|---:|---:|---:|---:|
| Development, 32 fixed groups | 12 | 9 | 4 | 7 | 25 / 26 |
| Held source, 32 fixed groups | 4 | 13 | 13 | 2 | 30 / 31 |

Both roles passed the unchanged E302 source floors of two changed and two controlled stable groups. The independent endpoint diagnostic found that every uncertified cutoff had no possibly eligible retained version. None failed due to a missing or conflicting clock of a competing higher version or to an observed clock interval crossing a cutoff. A stable case qualifies only with a positive later timestamp on a higher retained version. Seventeen other unchanged choices lacked that control.

The resulting 21 development and 17 held source decisions establish that this fixed retained catalog can support a small future native benchmark. The held scope has four changed cases, so this provides limited coverage of that transition. This is membership and numeric version rank under the registered broad UTC-offset assumption. It does not establish actual historical repository availability, first publication, installability, maintainer independence or model ability. A held benchmark would require its own sealed case construction and separate reader/scorer custody.

## Verify safe receipts

Use Python 3.11. The generated typed cause fixture tests no-possible candidates, interval ambiguity, missing and conflicting higher candidates, rank aliases and the controlled stable definition without contacting the publisher.

```sh
shasum -a 256 -c PACKAGE.sha256
python3 -B fixture_e307.py | cmp - generated-clock-fixture-safe.json
python3 -B verify_safe_e307.py --join native-e307-safe.json \
  --membership e305-membership-safe.json --action e299-actions-safe.json | cmp - verification-safe.json
```

Exact native replay also needs separately authorized local pre-existing roster reservations and the originally pinned official representations. This package contains no source bodies, names, raw versions, case labels, live action scopes or user identities. E302's narrower roster stop remains separate.
