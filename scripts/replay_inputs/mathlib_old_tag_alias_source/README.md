# Source-visible deprecation aliases in older Mathlib tags

The existing Mathlib clock comparison covers eight later release announcements and changed declaration headers. This source audit uses six earlier Git tags and asks whether explicit source deprecation aliases supply a different fixed-name revision task. Freeze three nonoverlapping two-tag blocks and two fixed files per block, independent of the source differences. GitHub resolves all six tag refs to specific commits. The first bounded release-object request for v4.22.0 returns HTTP 404. The alias audit therefore uses **version order**. Declarations' earliest public availability stays unresolved. [Later archive comparison](../../../docs/research/MATHLIB_RELEASE_CLOCKS.md) · [Official Mathlib tag refs](https://github.com/leanprover-community/mathlib4/tags)

All 12 public source files return HTTP 200, with two byte-identical to the local v4.23.0 checkout. Count the explicit single-line deprecation attribute and alias command after stripping comments. Fix the path and lexical scope. A stable control is a shared explicit alias with an unchanged written RHS, and a changed alias enters or leaves this exact source representation. Require disjoint lexical endpoints. These labels measure the same source path and alias declaration form. They leave reexports, compiled name availability in other modules, theorem equivalence, and any calendar clock outside scope.

| Version block | Entering or leaving explicit alias names | Stable aliases | Upper bound on disjoint change/control pairs |
| --- | ---: | ---: | ---: |
| 4.22.0 → 4.23.0 | 0 | 0 | 0 |
| 4.24.0 → 4.25.0 | 2 | 0 | 0 |
| 4.26.0 → 4.27.0 | 7 | 1 | 1 |

Even an upper bound permitting cross-path change/control matching falls below two in all three blocks. The one admitted pair is in the same file. Zero blocks qualify and no reader task is materialized. [Count-only receipt and source digests](../../../results/general_benchmarks_evidence_loss/ld12-mathlib-old-tag-alias-source.json)

For a fresh replay, keep the protocol and request receipts in a private directory together with the exact pinned files under `source_bodies/vTAG_Mathlib__...lean`. Verify body hashes against the aggregate, then run `python3.11 -B scan.py "$working_input" "$pinned_v4_23_mathlib_checkout" "$new_aggregate"`. The scanner checks nested comments and both inline and adjacent single-line attributes on generated fixtures. The published package contains no source bodies or matched alias rows.
