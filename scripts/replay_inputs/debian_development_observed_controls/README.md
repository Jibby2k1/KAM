# Debian development observed membership controls

Five authenticated development captures supply four adjacent publication comparisons. The frozen audit uses all eligible archived records in these captures. It excludes the 4,526 corrected historical fit families from all new owner roles, including the five components shared with the old development split. The expanded family rejoin uses signed Source identity metadata. Temporal status and wording predicates read the development indexes only.

| Observed control | Independent source capacity |
| --- | ---: |
| Duplicate wording whose published membership changes between one and two owners | 1 across all four blocks, or 0 when both exact owner addresses must stay present |
| Literal bare `Provides` cue whose published membership changes between one and two owners | 0 across all four blocks |
| Exact typed address that genuinely becomes present or absent | 116 across all four blocks, or at most 68 across two capture-disjoint blocks |

The three possible capture-disjoint block pairs each admit a verified witness of 12 exact absence controls per block. The temporal gate still fails because each ambiguity lane needs 24 controls across two capture-disjoint blocks. Exact typed absence refers only to publisher coverage of the specified address. Duplicate wording identifies a normalized publisher synopsis shared by distinct addresses. A bare alias identifies literal membership declared on the package record.

The earlier stable-membership and changing-Version audit already included all signed records. Its 21 duplicate-wording and 11 alias upper bounds use the older development-only family partition. Every corrected family-independent roster would also be independent under that finer partition, so the prior bounds still apply as upper bounds. The new estimates above use the distinct corrected grouping and a different membership-transition rule.

## Separate one-publication alternative

The fixed fifth capture supplies an exact family-only capacity of 57 duplicate-wording pairs and 21 strict literal bare alias pairs. A joint source witness selects 24 in each of five classes and all 21 strict alias pairs across 186 distinct families. This version-free membership scope supports the wording and exact typed presence controls. Its literal alias lane is three short of 24. One signed publication supplies no temporal replication or independently adjudicated semantic ambiguity.

## Verify

Run the count-only verifier and generated fixture from the repository root. These commands use Python 3.9 or newer and make no network calls.

```bash
replay=scripts/replay_inputs/debian_development_observed_controls
python3 -B "$replay/verify_aggregate.py"
python3 -B "$replay/audit_controls.py" --fixture
```

`audit_controls.py` archives the exact run and its original private scratch layout. Full source recomputation uses Python 3.11 with NetworkX 3.6.1, the [registered development catalog parser](../debian_ambiguity_absence/README.md), the original signed index ledger and catalog cache, and the [six-block source identity rejoin](../debian_six_joint_source/README.md). The signed family-identity replay is used only for grouping and protected fit/development sets. The aggregate package contains no catalog records, cue strings, source names, evaluation material, or outcomes.

[Count-only receipt](../../../results/general_benchmarks_evidence_loss/ld-debian-development-observed-controls.json)
