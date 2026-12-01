# NOAA NHC issued-forecast revision source qualification

The fixed pilot met the issuer-time source gate in three of four basin–season blocks after a mechanical format correction. Both qualifying typed forecasts in a storm pair describe the same valid UTC instant. The older record uses its 24-hour forecast and the newer record its 12-hour forecast. Their issue times are exactly 12 hours apart. A value is the integer maximum sustained wind forecast in knots. This audit measures revisions of the published forecast for a fixed instant.

| Basin and season | Selected storms | Eligible typed storms | Changed / stable | Exact role-disjoint matched pairs |
| --- | ---: | ---: | ---: | ---: |
| Atlantic 2021 | 6 | 6 | 0 / 6 | 0 |
| Eastern North Pacific 2022 | 6 | 4 | 3 / 1 | 1 |
| Atlantic 2023 | 6 | 5 | 3 / 2 | 2 |
| Eastern North Pacific 2024 | 6 | 6 | 4 / 2 | 2 |

A separate issue-time check required exact agreement with the official archive index and the full-date bulletin header. Two parsers independently agreed on storm identity, advisory number, both dates and wind fields for every retained pair. No recorded field verifies the first instant a version reached the public web. The archive preserves the agency's issued products and their printed clock, while the nominal forecast initialization is three hours earlier and the shared valid instant is separate. The issuer-clock result supports the stated published-forecast source qualification. It contains no evidence about weather forecast accuracy or model performance.

The fixed acquisition read four season pages, 24 storm indexes and 46 forecast bulletins, for 2,068,998 total response-body bytes. One selected cross-basin archive link represented an Atlantic lineage with an earliest Atlantic pair and was excluded without substitution. Two selected archive pairs contained corrected advisory headers and were excluded under the fixed regular-advisory rule. The original parser rejected a documented status marker attached directly to a UTC token. A shape-only diagnosis found that format in 19 downloaded bodies. The repaired parsers recognize the token delimiter, preserve the exact valid time, and still reject a target without its own numeric wind field. They changed the original two-block result to three on exactly the same bytes. Both outputs and both versions of the parser are kept. No new sources, phases, or floors were introduced during repair.

The 21 typed storm pairs coalesced to 19 conservative components. Matching requires a stable and a changed storm with the same older-wind 20-knot bin in the same block, and prevents reuse of storm components or issue dates. Keeping the timing and dependence restrictions did not reduce the five available matches compared with exact-identity-only coalescing. Eight valid matched edges were available across the three qualifying blocks. The source roster is small and reuses the same forecasting organization. This is a source capacity result, with no fitted or frozen reader scores.

## Replay from pinned private captures

The exact official URLs are enumerated prospectively in `selection-lock.json`; per-stage capture commitments and counts are in `transport-summary.json`. Use Python 3.11 with Beautiful Soup. `CAPTURE` points to private saved official index and bulletin files with their acquisition receipts. The capture and source link plans are excluded from this package. A fresh live retrieval can differ, so confirm archive and plan hashes before reproducing the original conclusions.

```sh
python -B metadata.py storm --work "$CAPTURE" --out local-storm-plan.json
python -B metadata.py advisory --work "$CAPTURE" --out local-advisory-plan.json
python -B qualify.py --fixture
python -B qualify.py --work "$CAPTURE" --plan local-advisory-plan.json --out local-original.json
python -B qualify_token_format_repair.py --fixture
python -B qualify_token_format_repair.py --work "$CAPTURE" --plan local-advisory-plan.json --out local-repaired.json
cmp aggregate.json local-original.json
cmp repaired-aggregate.json local-repaired.json
python -B verify_public.py
```

The frozen plans and both aggregates were reproduced byte-for-byte with a different Python hash seed. Credit NOAA, National Weather Service and National Hurricane Center for the original public material. The package contains only code, source scope, counts and commitments.

- [NHC Advisory Archive](https://www.nhc.noaa.gov/data/)
- [NHC forecast verification and issuance schedule](https://www.nhc.noaa.gov/verification/verify2.shtml)
- [NHC product and status-field descriptions](https://www.nhc.noaa.gov/pdf/NHC_Product_Description_2023.pdf)
- [NWS reuse terms](https://www.weather.gov/disclaimer)
