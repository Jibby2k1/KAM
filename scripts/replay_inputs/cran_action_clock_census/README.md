# Official CRAN action-log publication-clock census

E299 authenticated the 2,340,748-byte representation identified twice by the E296 HEAD check. The two exact If-Match GETs agreed byte-for-byte, SHA-256 `eec1f88d15243d29cbd52ce210106d025fffa2415f070b50d67d192cd5ab176e`. The decoded object was a 20,860,053-byte gzip-compressed R XDR v3 data frame with six character columns. The inert projector never decoded the User column and emitted count-only results. E293 and E295 remain their independently recorded transport stops. [Official R Core action source](https://svn.r-project.org/R/trunk/src/library/tools/R/CRANtools.R#L776) · [CRAN action semantics](https://cran.r-project.org/web/packages/repo.data/refman/repo.data.html#cran_actions)

| Source census | Count |
|---|---:|
| All action rows, October 1997–December 2026 | 228,332 |
| Publish / archive / remove rows | 211,186 / 16,359 / 787 |
| Publish rows with direct typed package and version strings | 211,179 |
| Distinct raw package–version keys in directly typed publish rows | 210,957 |
| Distinct packages with directly typed publish rows | 34,662 |
| Packages with at least two distinct numeric version keys | 25,879 |
| Numeric version keys with multiple raw spellings | 18 |
| Raw keys with multiple distinct usable time observations | 210 |

All publish times were second-resolved civil timestamps and carried no explicit offset. The separate repository consumer uses Europe/Vienna in its implementation. E299 did not use that convention to assign native UTC times. The conditionally conservative assessment below admits every UTC offset from −12 h to +14 h. These are action-clock bounds under that assumption, independent of whether a version remains in a retained archive. [Consumer action implementation](https://github.com/llrs/repo.data/blob/main/R/cran_actions.R) · [Consumer timezone setting](https://github.com/llrs/repo.data/blob/main/R/aaa.R)

| Registered UTC boundary | Typed publish rows with an undecidable side |
|---|---:|
| January 1, 2025 | 5 |
| July 1, 2025 | 34 |
| January 1, 2026 | 0 |

The first and second windows contain at least one definitely interior observation for 5,177 and 5,741 typed packages, respectively. These counts can include repeated keys and overlapping packages. No package, archive file, version roster membership, changed pair, stable pair, historical availability or first-public time was inferred. The next distinct qualification would reconcile each exact raw version token against a separately authenticated complete retained source listing and current DESCRIPTION record for the same package.

## Verify

Use Python 3.11 and run `shasum -a 256 -c E299_STAGE.sha256`. The generated fixture tests data frame and matrix decoding across compressed formats, including adversarial User bytes that cannot be decoded, conflicting clock observations, lexical version collisions, offset and minute boundaries, and transport length mismatch. It uses zero network and native source reads.

```sh
python3 -B fixture_e299.py | cmp - generated-fixture-safe.json
python3 -B verify_safe_e299.py --aggregate native-aggregate-safe.json | cmp - verification-safe.json
```

The exact historical live runner requires the E296 receipt, unchanged publisher validators and separate local access. A publisher change would stop replay without a retry. This package includes neither payload, decoded frame, raw source labels, per-package results, native IDs/timestamps, User values, source tarballs, nor locally restricted private credentials.
