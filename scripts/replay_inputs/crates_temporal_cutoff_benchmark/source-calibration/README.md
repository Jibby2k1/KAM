# Retained crates.io publication evidence

E256 is a controlled retrieval and cutoff feasibility study. The question asks which retained `X.Y.Z` record has the latest publication timestamp at or before an explicit UTC cutoff, or whether a finite interval contains a retained stable publication. The evidence comes from two agreeing frozen crates.io surfaces and two later captures. Historical availability, yanks, Cargo version resolution, deleted releases, and amendment of an earlier record remain outside scope.

The exact offline replay verified all 216 captured bodies, their request routes and UTC observation clocks, E250's sealed roster and the E253 typed source results. Each role has 45 pairs across 16 source components in eight in-role donor dyads. Complete evidence tables include two different crates, all verified retained versions, and both date queries against one unchanged table. Both table orientations matched the exact source oracle. Held tables range from 43 to 191 release rows and top out at 11,943 rendered bytes. Twenty-one held windows have genuine later stable-release distractors, spanning 13 original source components and all three bins. The qualified windows have zero in-interval prerelease/build distractors.

| Calibration policy | Strict cutoff pairs, hash order | Strict cutoff pairs, mirror | Individual cutoffs, hash / mirror |
|---|---:|---:|---:|
| Typed exact table | 45/45 | 45/45 | 90/90, 90/90 |
| Latest retained without query cutoff | 24/45 | 24/45 | 54/90, 54/90 |
| SemVer maximum after correct cutoff | 45/45 | 45/45 | 90/90, 90/90 |
| BM25 top 16, then exact temporal rules | 30/45 | 30/45 | 68/90, 68/90 |
| BM25 top 64, then exact temporal rules | 41/45 | 42/45 | 84/90, 85/90 |

A table cutoff matters on calibration. Calibration provides zero separation between timestamp and SemVer ranking after that cutoff. BM25 differences here probe evidence retention under fixed lexical budgets, not model accuracy or architecture. The interval metrics use the separate same typed interval reader, which conditions on each policy's available evidence and refuses false absence on incomplete evidence. Full-bank policies share coverage for interval judgments by design. Conditionally paired donor dyads are the units for any future uncertainty estimates, so only eight independent clusters are available in each role. No held lexical baseline, model score, or prompt was generated in the archived E256 result. An architecture study would need additional independently matched families and a practical physical prompt budget. A SemVer-versus-time mechanistic claim needs a separate, prospectively qualified discrepancy cohort.

Run `shasum -a 256 -c E256_PUBLIC_STAGE.sha256` and `python3.11 -B fixture_e256.py` for generated replay from this package. `SOURCE_HANDOFF_E256.md` describes authorized full offline source/calibration replay. Archived raw bodies, private transport ledger, source rows and roster bytes remain outside the package. Output tables contain aggregates only.
