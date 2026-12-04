# Matching matrix norm leaves an early direction advantage

The two matched generated method gaps persist on fresh diagnostic families. At each checkpoint, the alternative first borrows the trained-factor matrix's Frobenius norm while keeping its own direction. The remaining difference compares the two directions at that common norm. Original stock scores remain fixed. Each row averages the early budgets and unseen clause lengths. [Protocol](GAIN_DIRECTION_PROTOCOL.md) · [Exact aggregate](gain-direction.safe.json.gz)

| Rate | Alternative | Original strict gap, points | Alternative's gain from borrowing the full norm | Remaining full-model advantage at equal norm |
| ---: | --- | ---: | ---: | ---: |
| 0.045 | Frozen factors | +10.14 | +0.27 | +9.87 |
| 0.045 | Direct matrix | +4.95 | +1.37 | +3.59 |
| 0.015 | Frozen factors | +9.35 | +0.73 | +8.62 |
| 0.015 | Direct matrix | +5.50 | +4.01 | +1.49 |

The result against frozen factors is primarily a direction difference on this exchange path. Against the direct AdamW matrix, the contribution attributed to magnitude changes with the learning rate. The reciprocal comparison, which changes direction at the alternative's norm first, also leaves a positive direction advantage. That exchange has a different magnitude decomposition because strict predictions depend on both the signed feature contrast and the fixed stock margin. [Shared-stock scale derivation](STOCK_SCALE.md) · [Figure](../../../docs/demo/media/clause-norm-direction.pdf)

Score each arm and both source roles on 36,864 whole families per age across 12 fixed fits. The reconstructed FP64 matrices give the same strict and each-layout decision signs as the original native branches. The largest numeric margin difference is **0.0000608**. The independent analyses match byte for byte, with uncompressed SHA-256 `e11ce55bc78cb264785f7df9f7d68613bd14ee2ec6a4c9bd1e6750b21eb52a77`. The exchange is diagnostic for fixed functions. A certified convex comparison will test whether a different optimizer can obtain the needed direction from the same observed labels. [Convex comparison](../clause_covariance_convex_fit/PROTOCOL.md) · [Runner](replay_gain_direction.py) · [Generated fixture](fixture_gain_direction.py)
