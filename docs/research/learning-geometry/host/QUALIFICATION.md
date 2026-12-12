# Registered source and split audit

**Admission passed for 960 new website families.** The local SHA-256 registration was timestamped at 03:16:28 UTC on 12 December 2026 and independently copied and checked on HPG at 03:16:51 UTC. The exclusion preflight finished at 03:17:57 UTC before text acquisition. The candidate frame was sealed at 03:18:15 UTC. The independent split check finished at 03:21:13 UTC. The final qualification seal was written at 03:21:18 UTC. The first job was submitted at 03:21:40 UTC. These are project records, not a third-party public preregistration.

The file digest of the registration manifest was `9dd120773a9c81a59696c7519c69053adde3fd370ac6bd859a6c59ca13c17333`. The manifest bound the prior frozen gate receipts, analysis decisions, qualification method and split audit plan before access.

## Census

The pinned [FineWeb-Edu dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) supplied the test frame from revision `fc9850dff5e2d0f8f776efe41b24a1c49556cfc5`, shard `sample/10BT/000_00000.parquet`. The deterministic frame filled after 12 of 40 reserved row groups. The reader transferred 80,832,938 bytes. Each offer comprised two nonintersecting windows from a single new host family.

| Domain group | Offers | Prior text overlap | Within document | Across retained documents | Above quota | Retained | Target tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| .com | 640 | 15 | 11 | 0 | 294 | 320 | 76,309 |
| .org | 640 | 16 | 16 | 1 | 287 | 320 | 76,584 |
| Other | 640 | 20 | 12 | 0 | 288 | 320 | 76,406 |
| **Total** | **1,920** | **51** | **39** | **1** | **869** | **960** | **229,299** |

The rejection columns count host offers, assigning the first failing screen. The 869 offers above quota were never used for scoring. No new model predictions were used to replace rejections. The final test contains 1,920 paired windows with 491,520 target bytes. Host keys, target identities and short and long window hashes are distinct across the three panels.

## Audit boundaries

The historical reference covered 43 roles with 181,347 rows. The screen also excluded 5,154 parallel-study offers with 22,048 candidate windows. Host filtering included prior Web intakes and named publisher reservations. The historical scan reconstructed token bytes, verified hashes and screened the full input plus target. An independent pass bound the screen receipts and checked domain suffixes, group order, exact frame-to-tape mapping, UTF-8 boundaries, token positions, uniqueness, within-panel and cross-panel overlap, bank geometry and totals. It did not repeat the entire historical decode. All candidate domains, text, identifiers, reversible inputs and per-host results stay private.

[Detailed methods and limitations](METHOD.md)
