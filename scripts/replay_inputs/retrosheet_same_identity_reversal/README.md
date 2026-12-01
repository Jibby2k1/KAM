# Retrosheet same-team, same-day reversal qualification

> The information used here was obtained free of
> charge from and is copyrighted by Retrosheet.  Interested
> parties may contact Retrosheet at "www.retrosheet.org".

The four fixed regular seasons passed the source gate. The witness uses 48 doubleheaders with opposite winners, 32 matched same-winner controls, and 80 distinct unordered team pairings and date/venue groups. Each season contributes 12 reversals and eight matched stable controls. The two games in every admitted doubleheader share the same teams, home/visitor roles, date, and venue.

| Season | Eligible opposite-winner groups | Eligible same-winner groups | Admitted reversals, AL/NL | Matched stable controls |
| --- | ---: | ---: | ---: | ---: |
| 1974 | 68 | 69 | 6/6 | 8 |
| 1977 | 65 | 76 | 8/4 | 8 |
| 1980 | 47 | 50 | 7/5 | 8 |
| 1983 | 48 | 46 | 6/6 | 8 |

Two separate inning-score parsers agreed with the native final scores on all 938 games in the eligible 469 doubleheaders. Both compact stratum-count optimization and a separate graph covering 2,507 explicit candidate matches found a feasible witness under the fixed floors. The compact solution is the committed one. Each matched control shares the reversal's season, league, and two-game maximum margin bin. Team pairings are disjoint, and individual teams can recur across pairings. The study measures natural, structured game outcomes, with a future reader experiment separate from this source qualification. It makes no claim about the time at which a result first became available.

The four archives, official team lookup, and documentation comprised 1,369,504 payload bytes. Their reuse notice, published URLs, response identities, sizes and SHA-256 pins are in `source-receipt.json`. The decompressed archive members comprised 8,788,240 bytes. The first run stopped while resolving effective-year team codes. The official registry gives Houston and Milwaukee one lifetime row listing both leagues. A metadata-only correction applied the applicable league in the four locked years before the first outcome census. The schedule, role, score, matching and selection criteria stayed fixed. Both lock files are included. No game rows, selected IDs, case labels, or model results are contained in this package.

## Replay

Use Python 3.11, NetworkX 3.6.1, NumPy 2.4.6, and SciPy 1.17.1. `SOURCE` is a private folder containing the pinned publisher index, field guide, four annual ZIPs, official team ZIP, and the checked `source-receipt.json`. The authoritative URL, payload SHA-256, and exact byte length for every source are in the receipt. The included downloader can be run from a fresh copy of the two publisher documentation files. It validates the current server metadata before transfer. The replay checks bytes against the archived receipt, so changes to the publisher's mutable files will require the archived exact copies. A second qualification under a different hash seed produced a byte-identical count receipt.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B qualify.py --fixture
python -B qualify.py --source "$SOURCE" --out replay.json
cmp aggregate.json replay.json
```

- [Retrosheet Game Logs, archive links, and credit terms](https://www.retrosheet.org/gamelogs/index.html)
- [Retrosheet Game Logs field definitions](https://www.retrosheet.org/gamelogs/glfields.txt)
- [Retrosheet team chronology](https://www.retrosheet.org/chronology.htm)
- [MLB's league and expansion history](https://www.mlb.com/glossary/miscellaneous/expansion-era)
