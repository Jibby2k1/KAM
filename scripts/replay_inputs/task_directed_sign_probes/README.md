# E709 exact generated replay

The study uses only Python 3.11 and its standard library. Both
implementations work in exact integer and rational arithmetic.
The frozen design, scope and budget are in [PROSPECTIVE_E709.md](PROSPECTIVE_E709.md).
The [result](RESULT.md) reports the comparison and the three readout panels.

```sh
shasum -a 256 -c E709_SOURCE.sha256
python3.11 -B exact_e709.py > replay.safe.json
cmp replay.safe.json generated.safe.json
python3.11 -B verify_e709.py replay.safe.json > replay-independent.safe.json
cmp replay-independent.safe.json independent.safe.json
```

The first implementation clips polygons and searches the full declared
budget. The independent implementation reconstructs cells from line
intersections and their incident sectors, searches policies with bit masks,
and re-derives the exact support through signed half-planes. The source
receipt preserves the selected policies, area-weighted means, continuum
worst widths and rational support certificates. The independent receipt
gives replay counts.
