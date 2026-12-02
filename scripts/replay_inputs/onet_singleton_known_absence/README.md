# E219 · Exact occupation title owner versus scoped absence

The separate singleton-source gate passed. Calibration and held each have 96 matched known/absent pairs, drawn from 11 mutually disjoint major occupation families per role. Each pair exposes exactly eight canonical rows and holds the bank and row order fixed across all five typed views. This result leaves E217's held ambiguity independence gate unchanged. [Protocol](PROTOCOL_E219.md) · [Aggregate](aggregate.json)

| Source or diagnostic endpoint | Calibration | Held |
| --- | ---: | ---: |
| Admitted singleton source pairs | 96 | 96 |
| Positive wrong-row and absent lexical overlap controls | 77 | 69 |
| Exact publisher-owner oracle checks | 480 / 480 | 480 / 480 |
| Exact known owner with calibrated lexical diagnostic | 0 / 96 | 0 / 96 |
| Correct absence abstention with that diagnostic | 96 / 96 | 96 / 96 |
| Both correctly handled in the same lexical pair | 0 / 96 | 0 / 96 |

The fixed threshold grid selected 1 on calibration using the conservative tie rule. This caused the lexical diagnostic to abstain on all cues. The balanced 50% result therefore reflects the abstention floor. All exact known and different-owner controls have whole, globally singleton O*NET 30.3 ownership. Every absent control has a publisher-attested owner outside its shown bank and the original E217 visible scope. Repeating the same title twice preserves its exact source interpretation. No held model was queried, and no temporal, semantic unknownness or latency claim follows. [Calibration lock](calibration-lock.json) · [Independent replay](independent-replay.json)

Bank filler rows can recur within a phase. The study reports distinct and reused row counts and keeps whole majors disjoint across roles. Repeated views share the same source episode. A subsequent evaluation would need to respect those dependencies.

Source data come from O*NET 30.3 Database, U.S. Department of Labor, Employment and Training Administration, under CC BY 4.0. Selection, grouping and lexical scores are research modifications. O*NET® is a trademark of USDOL/ETA. [Data Dictionary](https://www.onetcenter.org/dictionary/30.3/text/job_titles.html) · [License](https://www.onetcenter.org/license_db.html)

## Offline verification

`$E217` points to the earlier authenticated scratch archive. It includes raw source tables held locally. `$E219_FRESH_PRIVATE` must be an empty owner-only directory. The program writes separate private reader and scorer wires there. The public package contains their immutable commitments and aggregate results only.

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -B build_e219.py --e217 "$E217" --output "$E219_FRESH_PRIVATE"
cmp "$E219_FRESH_PRIVATE/aggregate.json" aggregate.json
cmp "$E219_FRESH_PRIVATE/geometry-lock.json" geometry-lock.json
cmp "$E219_FRESH_PRIVATE/calibration-lock.json" calibration-lock.json
python3.11 -B verify_independent_e219.py --archives "$E217/private-source" --roster "$E219_FRESH_PRIVATE" | cmp - independent-replay.json
```
