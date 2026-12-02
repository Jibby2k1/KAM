# Confirmed Census geography frame for a later revision study

Two independent reads of the official 2020 national Census Places Gazetteer match byte for byte at **1,206,088 bytes**. Two independent projections check all **31,909** place rows. The wider source validator recognizes seven publisher-documented lettered codes. They stay outside the frozen numerical city, town and village eligibility rule, whose **18,271** national rows agree exactly across both projections. [Seven-row diagnosis](../wikidata_statement_revision_source/phase-f-diagnostic/READOUT_PHASE_F_V3.md)

| Role | Eligible rows before whole-component exclusions | Eligible cross-state homonym components | Eligible singleton components | Frozen addresses |
| --- | ---: | ---: | ---: | ---: |
| Development | 3,732 | 291 | 2,469 | 16 |
| Confirmation | 1,817 | 45 | 1,238 | 16 |

The deterministic roster uses six homonym and four singleton components per geographic stripe. Excluding all 380 short names shared by the two stripes makes the cohorts name-disjoint before ranking. The independent implementation reproduces both role files. The existing Wikidata QID and title reservation receipts still require comparison after any future identity mapping. Exact prior Census GEOID coverage is unavailable. The public record contains only counts and commitments. Both wire bodies and roster contents remain owner-local. Zero Wikidata queries or population values enter this phase. [Aggregate and roster commitments](aggregate.safe.json) · [Transport seal](transport.safe.json) · [Frozen protocol](PROSPECTIVE_E329.md)

Run `python3 -B verify_receipts.py` to verify the public result. The [original runner](confirm_e329.py) uses local private ancestors and a separate one-shot native scope. The result certifies an exact geography frame. Whether its historical versions contain enough usable population revisions remains open.
