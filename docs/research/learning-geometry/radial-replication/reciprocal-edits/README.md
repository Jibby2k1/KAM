# Why does a state exchange help one reader and hurt the other?

On 1,024 previously studied PNNL reports, fitting a coordinate map helped one reader and hurt the other in 95 of 96 paired fits relative to swapping states directly. At full strength 91.5% of the combined absolute change canceled, versus 40.0% with scrambled axes. At the starting point the slopes predicted the opposite ordering. A local linear explanation failed the full test.

## One example

We took a state produced by the first layer of one model and gave it to the other model’s remaining layers, its reader. CC used clamped weights during training. CS allowed the second layer to subtract. Both used clamped inference. We fit an orthogonal map on development states and used its transpose for transfer in the opposite direction. At zero both readers see the other model’s untransformed state. The baseline already includes the swap.

For width-192 dot attention, applying the map raised CC reader loss by 1.504 millinats per target and lowered CS reader loss by 1.813 on average. Their respective slopes predicted a 1.014 increase and a 2.322 decrease. These small discrepancies matter when most of two effects cancel.

![Paired savings, slopes and uncertainty](reciprocal.png)

## What changed with distance?

| Fitted orientation | Opposite signs | Cancellation | Linear fidelity |
|---|---:|---:|---:|
| Starting slopes | 67.7% | 51.0% | — |
| Halfway | 80.2% | 70.8% | 77.2% |
| Full map | 99.0% | 91.5% | 53.6% |
| Reflected displacement | 46.9% | 22.7% | 63.8% |

For paired gains a and b we divide the sum of |a+b| by the sum of |a|+|b| across fitted pairs, then subtract from one. This measures how much change cancels within pairs. Linear fidelity uses absolute prediction errors in the numerator. Reflection reverses the displacement from the donor state. Only the full positive step applies the fitted orthogonal map.

The control permutes and flips the axes of the map while keeping its spectrum. The fitted map has **51.4 percentage points more cancellation** at full strength [34.2, 72.7] but **42.6 points less** for the starting slopes [30.4, 64.9]. The full-step fidelity interval [21.7%, 67.1%] falls below the 75% threshold. Neither map met all 11 criteria. A finite change can therefore give a very different picture from the derivative. One control orientation cannot establish unique semantic alignment, and its displacement lengths can differ from the original.

## Evidence

We verified 384 prior cells and replayed 96 paired fits crossing two widths, two scorers, six starts and four orders. The same 1,024 reports each contribute 150 targets. The 50,000 paired bootstrap draws resample starts, orders and reports while retaining widths and scorers. Nominal 95% family intervals adjust for 33 tests. These fits share training data. This is exploratory evidence about edited models, with no improvement claim for ordinary predictions.

[Protocol](PLAN.md) · [Lean bounds and counterexample](proof/README.md) · [Tests](tests.csv) · [Settings](summary.csv) · [Decisions](decision.log) · [Independent audit](audit_reciprocal.log)
