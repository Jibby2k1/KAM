# E217 · Exact occupational title ownership source qualification

The two official O*NET® 30.3 text artifacts matched byte-for-byte across four ordinary requests. The two passes read 5,560,774 bytes total. Both named sources had exact published record counts, the documented columns and the same content hashes in both passes. Typed parsing began after both source matches. E216's separate conditional HTTP 412 stop remains preserved. [Transport receipt](transport.json) · [Original stop](preserved-e216-stop.json)

**The complete registered source gate failed on held ambiguity independence.** Exact supported owners, scoped absence owners and paired hard lexical controls passed in both phases.

| Registered capacity | Development | Held |
| --- | ---: | ---: |
| Supported exact owners | 408 | 354 |
| Scoped excluded owners | 131 | 117 |
| Same-major lexical matched distinct code pairs | 131 | 117 |
| Major families contributing matched pairs | 12 | 11 |
| Wholly visible ambiguous authored cues | 1,557 | 949 |
| Distinct ambiguity owner components | 11 | 4 |
| Required ambiguity components | 8 | 8 |
| Ambiguous cues in the largest component | 1,530 | 937 |
| Distinct exact owners in the largest component | 320 | 320 |

The large cue count does not supply independent ambiguity cases. The largest single component contains over 98% of qualified ambiguous cues in each phase. Before final labels the full source has 7,061 multi-owner keys. The lexical-filtered protocol excluded 1,082 cross-phase and 2,093 partially visible owner sets. The independent parser, breadth-first component traversal and alternate maximum matching reproduced the registered findings. [Primary aggregate](aggregate.json) · [Independent replay](independent-replay.json)

The cue labels describe exact publisher associations recorded in a named release and disjoint frozen banks. An absent owner is valid in the publisher source and outside the shown-bank scope. The result establishes neither naturally independent semantic ambiguity nor unknownness across an unrestricted open world. No prompts, model runs, latency or temporal values were measured. [Registered gates](PROTOCOL_E216.md)

Source data are from O*NET 30.3 Database, U.S. Department of Labor, Employment and Training Administration, used under CC BY 4.0. Our normalization, role grouping and bank creation are research modifications. O*NET® is a trademark of USDOL/ETA. [Official title schema](https://www.onetcenter.org/dictionary/30.3/text/job_titles.html) · [Official occupations schema](https://www.onetcenter.org/dictionary/30.3/text/occupation_data.html) · [Publisher license](https://www.onetcenter.org/license_db.html)

## Offline replay

`$E217_PRIVATE_SOURCE` points to the owner-only authenticated two table files and `transport.json`. The package includes no row contents or cue text. Commands use only offline archived bytes.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B qualify_after_dual_get.py --source "$E217_PRIVATE_SOURCE" --transport-sha256 593bebf4b2a1d82bd70676edf9c5e68c50736ee7a39aa1c571a82508cafc6231 --output replay-aggregate.json
cmp replay-aggregate.json aggregate.json
python3 -B verify_independent_e217.py --source "$E217_PRIVATE_SOURCE" | cmp - independent-replay.json
```
