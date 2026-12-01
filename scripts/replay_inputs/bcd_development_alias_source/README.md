# MDN development alias source capacity

The source-only screen uses the 32 already cached MDN Browser Compatibility Data development publications from 7.1.1 through 7.3.0. The exact cached publisher schema defines `alternative_name` and `prefix`. The typed alias combines the literal spelling with the browser and top-level feature namespace. The canonical path identifies each feature. Grouping coalesces feature owners using normalized source files, specification documents, and web-features tags from these development publications.

Across 31 adjacent publication blocks, **189** explicit alternate-name statement sets change in eight blocks. Including prefix-derived spellings raises this to **209** changes in 13 blocks. In both scopes, **zero** changed alias inventories involve two independent coalesced families. The bound already permits every potentially relevant support statement edit. Adding exact active browser-version intervals, compatibility flags, independent source provenance, or semantic review can only remove candidates from this inventory. The observation clock is MDN package publication. Browser release timing is a separate source field.

Run the standalone verifier from the repository root. It uses Python 3.9 or newer and requires no network or archive files.

```bash
python3 -B scripts/replay_inputs/bcd_development_alias_source/verify_receipt.py
```

`source_capacity.py` preserves the exact source audit and its original scratch layout. Recomputing it requires the 32 pinned development tarballs and publisher schema already verified by the [archived MDN source qualification](../../../results/general_benchmarks_evidence_loss/ld-bcd-revision-expansion-qualification.json). The public package contains only source code, published integrity commitments, and counts. [Aggregate receipt](../../../results/general_benchmarks_evidence_loss/ld-bcd-development-alias-source.json)
