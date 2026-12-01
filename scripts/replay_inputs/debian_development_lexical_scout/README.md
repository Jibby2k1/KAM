# Development lexical shortlist scout

The scout ranked about 37,400 signed, as-of Debian package profiles at each of five development captures. The ranking input contained opaque IDs and normalized synopsis tokens. The ranker sealed its output before the scorer loaded case labels and witness membership.

Exact typed and verbatim lookup recovered all 749 pairs at both dates. BM25 with trigram Dice rank fusion recovered 747 pairs at depth 64 after a fixed omission and reordering of the original synopsis. The mean token and trigram Dice comparison recovered 748. Warm batch-one p50 and p95 were 8.90 and 11.95 ms for the two rankers together on one local CPU thread, including retrieval through depth 128.

The primary arm passed the 95% synthetic readiness threshold. This transform retains vocabulary from the indexed synopsis. The development roster forms one dependency component. Independently authored query wording remains unqualified and unknown and ambiguous classes remain unenrolled. The scout did not fit a model or open natural evaluation data.

## Verify the aggregate

From the repository root, run

```sh
python3.11 -B scripts/replay_inputs/debian_development_lexical_scout/verify_aggregate.py
python3.11 -B scripts/replay_inputs/debian_development_lexical_scout/scout-source.py fixture
```

The first command checks the frozen public archive, reads the runner's syntax tree to verify the rank and scorer input boundary, and recomputes the gate from recall counts. It needs only the public package. The second command needs NumPy and uses a generated ranking, collision, and missing-query fixture.

The recorded aggregate bytes match the separate score readback from sealed development ranks. The published verification confirms the checked-in result and its consistency. Replaying the original ranks requires the authorized private input projections and seals.

## Source archive

[scout-source.py](scout-source.py) and [run-lock-public.json](run-lock-public.json) preserve the scientific code and settings. The archive replaces five host-specific source path literals and twelve host-specific lock keys with logical roots. [Publication manifest](publication-manifest.json) records both the archived digests and the exact original source and lock digests. [Frozen verifier](frozen-private-verifier.py) is the original private aggregate checker.

An authorized operator with the original layout can restore and checksum the exact source and lock with `restore_frozen_layout.py ORIGINAL_LAYOUT_JSON NEW_DIRECTORY`. The layout is a JSON mapping from `REPO`, `ARCHIVE`, `MATERIAL`, `REPLAY`, `SIDECAR`, and `RESEARCH_PARENT` to existing original absolute roots. A full score replay also needs the original restricted projections, typed and rank seals, and matching dependency receipts. A fresh preparation samples a new opaque-ID key, which can change tie order and measured timings.

[Sealed aggregate](../../../results/general_benchmarks_evidence_loss/ld-debian-development-lexical-scout.json) · [Source roster](../debian_synopsis_roster/README.md)
