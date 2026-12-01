# Remaining SemEval capacity for a matched learned readout

The four-family frozen panel consumes 96 distinct source components. Reserve every component in that panel and exclude mixed-family components as before. Assign at most one row from each remaining component to fit or development. Each fixed family needs 20 fit and eight development source components in each direction.

| Relation | Remaining pure components | Maximum balanced sources per direction | Gate |
| --- | ---: | ---: | --- |
| Cause–Effect | 95 | 36 | Pass |
| Instrument–Agency | 62 | 0 | Miss |
| Component–Whole | 88 | 44 | Pass |
| Message–Topic | 65 | 11 | Miss |

The exact bound for each family is the minimum of the two directional component counts and half the total rounded down. One component can support both directions and can be used once. A separate binary program with explicit component assignments reaches the same bound. Instrument–Agency has zero components left that contain the first direction. Stop before creating new fit or development files or running the learned comparison. The frozen-reader study uses an independent protocol. No official test member was opened. [Registered design](protocol.json) · [Counts and commitments](capacity.json) · [Prior source audit](../semeval_native_role_capacity/README.md)

Replay using the pinned original archive, Python 3.11, NetworkX 3.6.1 and SciPy 1.17.1.

```sh
PYTHONPATH=../semeval_native_role_capacity python -B capacity_check.py \
  --archive "$ARCHIVE" --parent ../semeval_native_role_capacity/aggregate.json \
  --protocol protocol.json --out replay.json
cmp capacity.json replay.json
```
