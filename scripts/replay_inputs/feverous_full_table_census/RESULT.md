# A complete same-table FEVEROUS evidence source

The annotation-only pass finds 106 strict page components, including 66 strong, in the exact original author development file. Strict means two same-verdict claims on the same table each retain at least one cell after subtracting any cell known to support the opposing claim. Strong requires at least two such cells per direction. Each chosen alternative is a complete original annotated set.

The next pass authenticates the original-development TabVer file and reconstructs complete ordered cell inventories on the owner side. It replays the original annotations and joins by exact claim identity, text and verdict. All 2,157 table copies are well formed. Across 1,478 distinct literal table IDs all 679 repeated copies match. Of the 454 same-table, same-verdict pairs on eligible tables, 452 also have enough shared background and pass both enumerators. The table names, claims and actual cell contents remain owner-local.

| Gate | Strict components | Strong components |
| --- | ---: | ---: |
| Annotation only | 106 | 66 |
| Complete table with address-only exclusives | 105 | 66 |
| Complete table with unique, nonempty bare values | 53 | 33 |
| Same cell type on both sides with the primary value guard | 50 | 30 |

The 53 primary components include 42 refuting and 11 supporting pairs. Median inventory width is 44 physical cells, with a range of 12 to 249. On the qualified cohort 85/106 endpoints have a complete evidence alternative of at most five cells and 106/106 have one of at most 25. These are annotation ceilings. No ranking was measured. All 33 strong components lack a recorded singleton alternative.

The preregistered development floor was 24 strict and 8 strong. The full-bank result qualifies its use as a development source. A separate original-train source check tested a disjoint fit, tuning and project-held allocation. The released derivative comes from the authors' pinned method using the ordered original table fields. The original SQLite source was not independently byte-replayed. Publisher blind test and article pages stayed closed. [Official source schema](https://fever.ai/dataset/feverous.html) · [Pinned author derivative method](https://github.com/Raldir/TabVer/blob/89efb176760728b37135d1c0f0636acd80f1162c/src/utils/insert_tables_into_feverous_json.py)

[Annotation-only aggregate](receipts/validation-table-census.safe.json) · [Full-table aggregate](receipts/full-table-development.safe.json) · [Frozen qualification](PROSPECTIVE_E626.md) · [Annotation census replay source](E625_SOURCE_V1.tar.gz)


## The original-train allocation stops at source capacity

The exact original-train annotations have 71,291 rows and the authenticated TabVer train carrier has 20,203 complete table copies behind 18,836 processed claims. Before screening the full tables, the annotations give an optimistic 757 strict and 455 strong components. With the same bare-value rule and full bank, the combined train/development graph has 342 strict and 169 strong train-eligible components. Reserving the entire original development role and excluding authenticated FEVER, TabFact, previous title reservations and QuAC overlap leaves **310 strict including 151 strong**. The fixed allocation of 128 fit, 48 tuning and at least 200 project-held needs 376 strict and 116 strong. The shortfall is 66 strict, with the strong threshold met. The pre-exclusion full-bank count also falls below 376. No role ledgers, fitted model, ranked list or test metric were produced. [Complete capacity stop](receipts/train-partition-stop.safe.json)

The unit is an exact retained component under the declared page, claim and table-family graph. Some historical sources and aliases remain unresolved. In a separate study, placing explicit row and column context in every candidate could distinguish repeated bare values. It would define a different visible representation and would need its own source checks.
