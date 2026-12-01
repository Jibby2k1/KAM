# Signed Debian ambiguity and associated address absence

The development-only audit uses five archived imports and four adjacent blocks from signed `sid/main` and `trixie/main` catalogs. Both sides of each block use actual `Architecture: amd64` records. Present concrete addresses have a unique binary Version and an exact corresponding signed Source record. Families coalesce by exact Source name or authenticated normalized project identity within development. All outputs contain source-level aggregate counts. [Registered protocol](protocol.json)

| Strict lane | Cue–block rows | Per block | Distinct cues | Exact Source names | Coalesced families |
| --- | ---: | :--- | ---: | ---: | ---: |
| Duplicate normalized synopsis | 53 | 11 / 13 / 18 / 11 | 43 | 73 | 70 |
| Bare-query Provides collision | 43 | 6 / 7 / 6 / 24 | 36 | 36 | 36 |
| Provides collision with two literal unversioned declarations | 39 | 6 / 5 / 5 / 23 | 34 | 32 | 32 |
| Associated alternate typed absence | 984 | 245 / 101 / 300 / 338 | 629 | 234 | 192 |
| Associated alternate typed absence with family absent from alternate Sources | 243 | 42 / 57 / 52 / 92 | 195 | 111 | 110 |

The collision lanes require two concrete owners from different families, different candidate Versions on both dates, at least one real Version change and the registered literal leakage controls. The bare Provides query admits a member declared with or without a Version constraint. The literal unversioned sublane requires both declarations to carry no Version constraint. The associated absence classification concerns an exact typed address eligible in `sid` but absent from the separately signed `trixie` package index on the same effective dates. It describes catalog coverage under the explicit address scope. Assessing semantic unknowns or human disambiguation needs separately qualified observations. [Aggregate results](../../../results/general_benchmarks_evidence_loss/ld-debian-ambiguity-absence-development-summary.json), [literal-membership replay](../../../results/general_benchmarks_evidence_loss/ld-debian-ambiguity-absence-development-replay.json)

The preregistered 24-per-class development capacity gate failed. Even before enforcing cross-class exclusions, the union of coalesced families limits every pair of capture-disjoint blocks to at most 21 duplicate synopsis cases and 11 Provides collisions. The best greedy witness found 19, 11 and 24 cases respectively, with 84 distinct families. Its blocks share one signed alternate catalog byte state. Restricting to two blocks with disjoint alternate envelopes and binary/source bytes gives a best witness of 16, 11 and 24 with 78 distinct families. The complete strict panel forms one component after accounting for shared captures. Five imports contain five unique `sid` publications and only two unique `trixie` publications. Additional signed captures and cross-phase family exclusions would be required to qualify an independent future temporal roster.

## Catalog-scoped ambiguity alternative

A version-free membership task can use a single current signed Packages and Sources snapshot. Contrast bare virtual names with exactly two literal unversioned members from disjoint coalesced families against matched one-member names, excluding names that are also concrete package addresses. Hold out names, member families and normalized virtual namespaces during tuning, and score exact provider sets and ambiguity abstention separately. This design makes the ambiguity label depend on signed membership rather than the coincidence of a Version edit. Across the current development blocks, 927 core cue–block rows with 234 distinct cues and 531 families have stable full membership declared entirely without Version constraints. The single-snapshot two-member roster still requires its own eligibility and held-out checks.

## Verify

The portable aggregate verifier reads the two public receipts and checks exact source/protocol commitments, class totals, block reuse and the capacity decision. Python 3.11 and its standard library are sufficient.

```sh
replay=scripts/replay_inputs/debian_ambiguity_absence
python3.11 -B "$replay/verify_receipt.py"
```

For a source replay, use the original verified archive cache with `plan.json`, `snapshots/signed-budget.json`, `bounded-fetch-ledger.json` and the 14 required content-addressed development indexes. The runner verifies the exact original archive lineage and reads its pinned local cache. A completed private replay with a different Python hash seed regenerated the exact summary bytes while checking all recorded sublane counts.

```sh
umask 077
work=$(mktemp -d)
registered=results/general_benchmarks_evidence_loss/ld-debian-ambiguity-absence-development
python3.11 -B "$replay/audit.py" --catalogs "$authenticated_cache" --repo . --output "$work/summary.json"
cmp "$work/summary.json" "${registered}-summary.json"
PYTHONHASHSEED=19 python3.11 -B "$replay/replay_sublanes.py" \
  --catalogs "$authenticated_cache" --repo . --original "${registered}-summary.json" --output "$work/replay.json"
cmp "$work/replay.json" "${registered}-replay.json"
```
