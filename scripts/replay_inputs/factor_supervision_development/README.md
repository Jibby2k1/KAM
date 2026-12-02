# Explicit factor supervision in a causal prefix learner

This generated development experiment asks whether a shared four-coordinate feature learns both signed teacher factors when they are directly supervised. The learner fits the current episode from strictly earlier scalar responses using a causal ridge solver. The three training objectives share initial tensors, exact ordered training input draws within each seed and 442,368 scalar response exposures per fit. Teacher and crossed targets are deterministic input functions with the same auxiliary weight and the same construction cost.

## Development decision

The held release gate required both architectures to pass together in at least four of the same five fit seeds. A pass required direct teacher-coordinate R² of at least 0.25 and absolute late normalized MSE gains of at least 0.05 over both the learner's own prior-only prediction and its matched scalar-only fit. All 30 L4 fits sealed and assessed the same 384 fresh development episodes per fit.

| Architecture | Seeds passing all three conditions | Mean teacher R² | Mean late nMSE gain over own prior | Gain over scalar only | Gain over crossed |
|---|---:|---:|---:|---:|---:|
| K4 bank | 3/5 | 0.1668 | 0.1134 | 0.3474 | 0.2517 |
| T1 widened dot | 2/5 | −0.0829 | 0.0624 | 0.2380 | 0.0580 |

Only seed 320063 passes in both. Neither new held law panel was generated and the earlier E290 held roles stayed closed. The positive mean scalar-loss gains describe the development learners. They leave open whether the fitted representation generalizes or whether the bank changes the chance of learning both factors. The five paired seeds and the shared development panel constrain inference. The crossed target keeps both individual teacher signs balanced given the permitted crossed coordinates and prefix history while sharing their joint product in the stated controlled law. [Prefix risk proof](../prefix_crossed_fiber_risk_lean/README.md)

The preregistered [design](PROSPECTIVE_E320.md) gives the training and release rules. HPG L4 canary 53796349 admitted the run. GPU array 53796839 and CPU job 53796840 completed. The stage manifest commitment is `fc4bcc6b0eb154e2a49c972a892cd0964194bc57510101bcd68b99707f7bc4bb`.

The [development receipt](development.json) contains aggregate fit, checkpoint and development checks. The independent [readback](replayed-decision.json) reconstructs the gate from all 30 cells. It can be reproduced without a GPU or addressed held data.

```sh
python3 verify_development_readback.py development.json c0ee29e188f847b5b13bc96566cea8a3aceb3cf59b5f1c131c2596b8dcf49c11
```
