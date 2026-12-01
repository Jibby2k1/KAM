# Wikimedia disambiguation revision metadata

The frozen pilot took the first 12 distinct main-namespace rows in one existing 25-member category slice, with no screening or replacement. It alternated six pages per cohort and used stable page IDs to retrieve one revision at or before each UTC cutoff. Only revision identifiers, timestamps, sizes and hashes were requested. [Selection and request protocol](revision-metadata-protocol.json), [official revision API](https://www.mediawiki.org/wiki/API:Revisions)

| UTC cutoff years | Complete pairs | Visible SHA-1 changes |
| --- | ---: | ---: |
| 2020 to 2022 | 6 / 6 | 5 |
| 2023 to 2025 | 4 / 6 | 2 |

All 24 requests completed without a stop instruction. Three late-cohort cutoff responses returned no revision, affecting two pages. The registered advance rule required at least five complete pairs and two byte changes per cohort, so the result missed. The 10 complete pairs establish dated revision identities and seven visible source-byte differences. Direct-link membership changes require a separate source audit. [Count-only receipt](../../../results/general_benchmarks_evidence_loss/ld-wikimedia-disambiguation-metadata.json)

The package preserves the exact count-only receipt, protocol and original runner. The existing category snapshot is identified by digest and stays outside the package. The archived verifier needs neither page metadata rows nor network access. An optional path verifies the original local category commitment without printing identifiers.

```sh
python3 -B scripts/replay_inputs/wikimedia_disambiguation_metadata/verify_receipt.py
```

The proposed next source check uses a new category slice and verifies pre-2020 revision existence before freezing the temporal sample. The prospective plan and generated fixture are separate from the measured metadata result. [Prospective design](prospective-source.md)
