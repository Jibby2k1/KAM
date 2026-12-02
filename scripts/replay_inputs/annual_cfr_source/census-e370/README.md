# Annual CFR commissioning census

The four exact GovInfo volumes passed identity checks and the two content parsers agreed on all four. The commissioning census found **3 matched change/control pairs**, with **3 in Title 13 and 0 in Title 16**. The independent capacity checker confirmed that maximum. The frozen floor requires at least **6 overall, 2 in each title and 2 semantic unit classes**. The source stopped at commissioning. Replication volumes stayed closed and no model comparison ran. [Census receipt](census-v1.safe.json) · [Frozen matching rules](../metadata-e362/PROSPECTIVE_E362.md) · [GovInfo annual CFR](https://www.govinfo.gov/help/cfr)

| Commissioning title | Exact decimal-change leaves | Eligible stable sections | Maximum pairs | Matched units |
| --- | ---: | ---: | ---: | --- |
| 13, Small Business Administration | 4 | 215 | 3 | 1 amount, 2 percentage |
| 16, Federal Trade Commission | 0 | 49 | 0 | 0 |

The first identity-only pass stopped before content comparison. The second qualified the exact as-of date printed in each volume's own cover and the agency heading in each body chapter's local table of contents. That heading supplied chapter identity only. The content comparison used body sections and required whole-section equality for stable donors. Printed Federal Register citations served as section-local evidence of change. The endpoint dates are edition revision dates. [Initial identity stop](identity-v1.safe.json) · [Affirmative identity](identity-v2.safe.json) · [Implementation lock](CENSUS_LOCK_E370.md) · [Four-volume custody](../body-e369/transport.safe.json)

The released files contain source code, generated fixtures, counts and commitments. The original XML bodies and publisher schema are retained in owner custody. The census receipt has SHA-256 `b5ee29efb75063407090c9150703355d7816f745f91a0be832984f73555090eb`. [Release checksums](RELEASE.sha256)

Run the generated checks with Python 3.11 and NetworkX 3.6.1 from this directory.

```sh
shasum -a 256 -c RELEASE.sha256
python3.11 -B fixture_identity_e370.py
python3.11 -B fixture_census_e370.py
```
