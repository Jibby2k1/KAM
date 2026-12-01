# E175 · Official retail-sales archive passed provenance and stopped on stable-pair capacity

All eight frozen Retail Sales Index time-series editions passed closed archive and publication-clock checks. Native CSV and XLSX agreed exactly on 608 typed monthly cells across 16 immutable files. The cumulative acquisition was 34,920,582 bytes, including the original metadata attempts. The registered stable-history floors failed in both panels, which kept prompts and model scoring closed. [Source qualification](receipts/source-qualification.json) · [Independent direct CSV readback](receipts/independent-capacity-readback.json)

| Frozen panel | Raw changed / stable transitions | Unique changed / stable components | Required in each class |
| --- | ---: | ---: | ---: |
| 2023 development, seasonally adjusted volume | 171 / 45 | 79 / 1 | 16 |
| 2025 held, seasonally adjusted current-price value | 171 / 45 | 78 / 2 | 24 |

A component is one fixed series and reference month. Stable status required exact equality across all available registered transitions for that component. The stable development class covered one series and one transition. The stable held class covered one series and two transitions. Both changed classes passed all source-capacity gates. The strong typed two-clock reference and direct adjacent-edition reference agreed on every candidate. Latest-only gave both correct on the stable components and zero changed components. The two panels use different index types and disjoint series, calendar months, and release editions. These are source results, with no learned transfer measurement. [Frozen scope and gates](PROTOCOL.md) · [Design](design.json)

The initial metadata attempt passed seven of eight required editions. The frozen rule incorrectly expected the 25 July 2025 edition to be superseded in mid-August. The exact same edition was scheduled for replacement on 22 August and was superseded on 5 September at 07:00 publisher time after documented quality assurance. A separate chronology amendment preserved both times and the original stop before any archived file body was retrieved. It kept edition v117, all fixed series and windows, both floors, and the original cumulative byte accounting. The first format assessment exposed a title parser that accepted only abbreviated seasonal-adjustment labels. The compatibility pass accepted the equivalent publisher spellings `Volume Seasonally Adjusted` and `Value Seasonally Adjusted` on the same captured bytes before producing any capacity counts. [Initial stop](receipts/independent-metadata-stop.json) · [Chronology commitment](chronology-amendment-v2.json) · [Parser compatibility lock](receipts/parser-compatibility-lock.json)

Source: Office for National Statistics licensed under the Open Government Licence v.3.0. [Closed edition archive](https://www.ons.gov.uk/businessindustryandtrade/retailindustry/datasets/retailsales/current) · [Publisher release-delay notice](https://www.ons.gov.uk/businessindustryandtrade/retailindustry/bulletins/retailsales/june2025) · [ONS terms](https://www.ons.gov.uk/help/terms-conditions).

## Verification and offline replay

Use Python 3.11 and the standard library to check the aggregate, stop decisions, chronology, and exact study-file commitments.

```sh
python3.11 -B "$PACKAGE/verify_public.py"
```

Offline replay requires Python 3.11 and Beautiful Soup. Give it the original authorized root containing the captured `publisher-metadata-private`, `publisher-metadata-amend-v2-private`, and `native-private` directories. It verifies the private input hashes and runs the exact compatibility qualifier in a temporary directory. It compares the resulting aggregate report byte for byte. The package contains hashes, custody receipts, and aggregate values. Source rows and publisher file bodies stay private.

```sh
python3.11 -B "$PACKAGE/replay.py" --archive-root "$AUTHORIZED_E175_CAPTURE"
```
