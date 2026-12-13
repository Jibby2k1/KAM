# A local slope reverses the order of two interventions

Two trained models exchange the state after their first layer. Each model reads the other's state with its own later layers. Can we predict the effect of moving halfway toward a better coordinate alignment? A straight line misses a systematic bend. The same pattern seen on PNNL survived a change to 1,024 European research projects.

![Error and cancellation](shape.png)

[Explore the two readers](https://www.raulv.dev/KAM/two-readers.html) · [Protocol](PLAN.md) · [Analysis rules](STATS.md) · [Source](intake/SOURCE.md)

## What changed

The CC model trained with clamping in both layers. CS allowed signed contributions in layer two during training. Both use clamping at evaluation. Use the unaligned swap as zero. Take one step along the straight path to the development-fitted orthogonal alignment, and one step equally far backwards. Repeat for a control with scrambled axes. Each gain G is the decrease in calibrated loss relative to zero.

A linear response has equal and opposite gains. Their average E therefore measures what the straight line misses. If G(t) = St + Et², the gain halfway is S/2 + E/4. We measured the slope S at zero and both endpoints on each project, leaving the halfway response out. Higher even powers also enter E. The [Lean derivation](proof/README.md) gives sharp error bounds under a specified remainder envelope. We have no network-wide certificate for that envelope.

| Map | Midpoint MAE per project, slope → corrected (millinats/target) | Reduction, adjusted interval | Reduction after averaging projects per reader |
|---|---:|---:|---:|
| Fitted | 0.11467 → 0.00684 | 94.03% [93.71, 94.38] | 99.49% |
| Scrambled | 0.06524 → 0.00489 | 92.51% [92.17, 92.84] | 99.69% |

Compute cancellation by adding each pair's two mean gains, taking absolute values and summing over pairs. Divide by the sum of absolute individual gains and subtract from one. Equal and opposite gains cancel completely. Two gains pointing the same way never cancel.

The slope suggested **52.8% fitted vs 93.8% scrambled** cancellation. At the full step we measured **91.7% vs 42.9%**. Using S + E reconstructed both within 0.016 percentage points. Averaging the two readers can therefore hide a substantial difference between their responses. Cancellation alone says nothing about which model predicts text better.

## Evidence and limits

All eight primary requirements passed. Each project contributed 150 targets. The 96 pairs cross two widths, dot and radial scoring, six starts and four orders. We resampled starts, orders and 166 funding calls jointly in 50,000 draws with correction for ten comparisons. Organizations recur across calls. The projects were shared with other studies and the source has been used before. Results condition on these fits and controls. This is interpolation on the same projects with endpoint observations. It gives no evidence that radial beats dot or that a new project can be forecast without its endpoints.

[Intervals](tests.csv) · [Breakdowns](summary.csv) · [Pair measurements](fits.csv) · [Decisions](decision.log) · [Independent checks](audit.log)
