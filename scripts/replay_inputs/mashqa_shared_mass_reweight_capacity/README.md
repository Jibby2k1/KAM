# Source admission for shared-positive mass reweighting

The original fixed training recipe requires at least **200** informative fit components and **64** in the original train-derived tuning. The exact capped source has **235 fit and 50 tuning**. The training gate stops there.

A separately scoped count expands only the original 383 tuning components. It replays the capped 1,000 rows and adds every other eligible original training endpoint in those components. The new capacity is **207 informative components over 2,730 rows**, with **157** informative components added. The original 5,600 fit rows, five model seeds, fixed rate and age, and 772 held components stay pinned. Model training is a separately sealed step. The first stop remains valid for the original smaller tuning scope.

[Original registered scope](../retrieval_shared_mass_reweight/README.md) · [Capped source receipt](receipts/e476-original-capacity-stop.safe.json) · [Expanded count-only source and gate](source-e481/README.md) · [Capacity receipt](receipts/e481-expanded-source-capacity.safe.json)
