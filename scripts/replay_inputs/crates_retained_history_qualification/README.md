# Qualify a retained crates.io temporal source

The fresh source pass rechecked exactly **36/36** current owners before fetching histories for the frozen E250 roster. It completed **216/216** requests with zero retries, read **12,067,824** body bytes and used **270.68 seconds**. Two API and sparse-index history captures and a final owner pass used fresh bytes throughout. The typed filter excluded three histories with unresolved in-window publisher identities. One bridge component per role was excluded under the inherited rule.

| Frozen role | Assigned → qualified components | Changed pairs / components | Stable pairs / components | Changed pairs by age bin | Stable pairs by age bin |
| --- | ---: | ---: | ---: | --- | --- |
| Calibration | 18 → 16 | 15 / 9 | 30 / 14 | 6 / 5 / 4 | 9 / 10 / 11 |
| Held | 18 → 16 | 18 / 13 | 27 / 14 | 5 / 8 / 5 | 11 / 7 / 9 |

Both roles pass the preregistered changed and stable floors. A stable window means the captured retained records contain zero qualifying change in that window. The scope is the retained registry captures and the exact qualifying rules. Three additional audit windows in each role miss the frozen noise floor. This is source feasibility. A future evaluation must separately establish query semantics, matched distractors, and model accuracy. The public receipt includes only counts and hashes. The roster, captured response bodies and case-level labels remain in source custody.

Verify the source and rerun the generated fixture without contacting the registry.

```sh
shasum -a 256 -c PACKAGE.sha256
cd source
shasum -a 256 -c E253_STAGE.sha256
shasum -a 256 -c PRE_METADATA_E253.sha256
python3.11 -B fixture_e253.py | diff - fixture-generated.json
```

[Aggregate source qualification](aggregate-safe.json) · [Owner check](current-owners-safe.json) · [Frozen protocol](source/PROTOCOL_E253.md) · [Prior transport stop](../crates_lower_rank_transport_stop/README.md)
