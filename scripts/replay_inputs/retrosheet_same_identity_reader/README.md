# Retrosheet game-slot reader panel

> The information used here was obtained free of
> charge from and is copyrighted by Retrosheet.  Interested
> parties may contact Retrosheet at "www.retrosheet.org".

The materialization exactly reconstructs the selected source witness of 48 opposite-winner doubleheaders and 32 matched same-winner doubleheaders. Both records in a unit use the same historical date, venue, and home and visiting clubs. Their recorded game slots and final scores determine the winner. The primary A/B panel changes the requested slot while showing the same two original records. Each unit has both winner and loser questions, both record orders and both answer layouts, crossed with both slots for 16 presentations. Stable pairs preserve the correct team after a slot change. Reversal pairs change it. Context text and candidate identities stay fixed within each slot contrast.

| Phase | Source years | Units | Valid A/B presentations | Optional A/B/C guard presentations |
| --- | --- | ---: | ---: | ---: |
| Fit | 1974 and 1977 | 40 | 640 | 960 |
| Development | 1980 | 20 | 320 | 480 |
| Held out | 1983 | 20 | 320 | 480 |

The optional guard panel is separate and gives three equally sized, explicitly typed branches. A real slot-1 request has one matching record. Changing only its date has zero matching records in this displayed bank. Omitting the slot matches both records. The instructions require a unique game even when the two games have the same winner, and option C stays fixed under the A/B mirror. The independent prompt-only oracle parsed the displayed key, counted visible records, and recomputed every held-out and non-held-out role answer. It agreed with the separately joined qualification witness on all 3,200 presentations. The guard concerns ambiguity or absence in the shown records. The experiment makes no calendar publication-time or natural-prose claim.

Exact model scores would be produced separately. Only `prompt` from each blind row enters a model. The accompanying cell metadata carries the physical slot and order fields and can group four repeated views within each `(slot, asked role)` condition. Model-score joins can use opaque row IDs after scoring is sealed. Truth files are separate and describe direction, expected answer, and the 32 stable-control joins. The structural oracle is an inference-visible reference. No model results are in this package.

Replay with Python 3.11 and the independently pinned source qualification package. `SOURCE` is the private directory holding original publisher files pinned by SHA-256. `CAPACITY_CODE` and `CAPACITY_RECEIPT` point to the published qualification source code and count receipt. Regeneration has byte-identical files under a different Python hash seed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B materialize.py --fixture
python -B materialize.py --source "$SOURCE" --qualification-code "$CAPACITY_CODE" \
  --qualification-receipt "$CAPACITY_RECEIPT" --out local-private-panel
cmp reader-receipt.json local-private-panel/reader-receipt.json
```

[Retrosheet archive and use notice](https://www.retrosheet.org/gamelogs/index.html) · [Source field definitions](https://www.retrosheet.org/gamelogs/glfields.txt)
