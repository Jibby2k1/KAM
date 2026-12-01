# E178 source check for ONS earnings revisions

**The registered source gate failed before any earnings data-file access.** The current official EMP Search API returned all 458 distinct advertised CDIDs in one response. Of these, 38 titles identified nominal GBP non-seasonally adjusted total weekly earnings levels. Zero explicitly excluded arrears, 34 explicitly included arrears, and four left the treatment of arrears unstated. The registered definition required explicit exclusion of arrears to use a single pay concept across groups. No industry roster was admitted. [Protocol](PROTOCOL.md) · [Count-only qualification](metadata-qualification-v1.json) · [ONS Search API](https://developer.ons.gov.uk/search/search/)

A descriptive sensitivity checked the explicit including-arrears type separately. Thirteen ownership or broad aggregate rows were excluded. The remaining titles gave 19 unambiguous industry families plus one ambiguous construction family with two CDIDs. Even resolving that duplicate and assuming the remaining named families have non-overlapping SIC contents and confirmed historical availability gives at most 10 per phase. Three primary opportunities yield at most 30 candidate components per phase, below the 32 combined stable and revised cases required. The sensitivity leaves the registered definition and threshold in place. [ONS earnings methodology](https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/earningsandworkinghours/methodologies/averageweeklyearningsqmi#revisions-policy) · [Labour-market data guide](https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/employmentandemployeetypes/methodologies/aguidetolabourmarketdata#earnings)

| Chronology check | Development 2023 | Held 2025 |
| --- | ---: | ---: |
| Planned boundaries including predecessor and close | 7 | 7 |
| Scheduled 07:00 local archive boundaries in EMP and EARN03 | 7 in each | 7 in each |
| Clock independently bound in dated release markup | 7 | 4 |
| Expected provisional month extracted from the dated AWE heading | 7 | 0 |
| Successor confirmed in both dated release and AWE heading metadata | 6 | 0 |
| Exact closed EMP vintage bindings qualified | 0 | 0 |

The 2023 dated AWE headlines align with the complete January to July coverage ladder and the February through June selected first provisorals. The two archives use supersession timestamps. The procedure retained separate scheduled and correction rows. ONS described the 12 September 2023 11:15 correction as confined to July 2020, outside the locked reference months. The 2025 headings did not expose the pinned latest-month pattern, and three dated release pages missed the strict clock extraction. The review preserves those as unresolved extractions. The second EMP archive response had the same byte size and a different digest, so no exact native route identity was accepted. This does not establish a change to the release schedule or underlying values. [EMP archive](https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/earningsandworkinghours/datasets/averageweeklyearnings/current) · [EARN03 archive](https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/earningsandworkinghours/datasets/averageweeklyearningsbyindustryearn03/current) · [April 2023 dated release](https://www.ons.gov.uk/releases/uklabourmarketapril2023)

The bounded transport performed 42 site/API requests and received 4,496,650 metadata bytes. Neither data-file links nor observation APIs were followed. There were no model or HPG calls. E175 was a distinct source study. [Independent prospective source](BLS_CES_PROSPECTIVE.md)

## Offline replay

This package carries exact acquisition and qualification source, design locks and the aggregate. The two input projections contain current official series metadata and typed release metadata. They are kept outside the package and their hashes are recorded. A replay with those projections reproduces the aggregate byte for byte without internet access.

```bash
shasum -a 256 -c SHA256SUMS
python3 -B qualify.py --initial "$E178_INITIAL_METADATA" --completion "$E178_COMPLETION_METADATA" --output "$NEW_AGGREGATE"
cmp metadata-qualification-v1.json "$NEW_AGGREGATE"
```
