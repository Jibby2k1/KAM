# A locally better update can train a worse model

A small decoder took 512 AdamW steps. At 48 points along that path we asked what would happen if one update followed only the current gradient, scaled by Adam’s second moment. Each parameter tensor moved as far as AdamW proposed before weight decay. This alternative reduced loss on the next batch more often than AdamW did, winning **735 of 864** probes. When we kept taking it after the first 128 ordinary updates, it lost all **36** paired final comparisons across two attention variants, two domains and nine starts.

![Interventions and trajectories](bridge.png)

## Two questions with different answers

Imagine trying a different direction and then returning to the original path. The left panel repeats this test at the actual states visited by AdamW. The right panel lets the alternative change the next state, which also changes the gradients and optimizer history used later. The first intervention at step 128 favored AdamW on average. The one-step advantage appeared mainly at later reference states. We cannot infer that repeated replacement reverses a win from every starting point.

| Attention | One-step FineWeb wins | AdamW FineWeb perplexity | Replacement perplexity | Replay lengths perplexity |
|---|---:|---:|---:|---:|
| Dot | 367/432 | 29.49 | 34.66 | 35.35 |
| Radial | 368/432 | 29.29 | 34.30 | 34.95 |

The replay control copied the original non-decay lengths tensor by tensor, update by update. It too lost. Parameter distance alone cannot explain the gap in this experiment. We retained the full AdamW baseline. The intervention changes the numerator direction. The local variant still uses momentum to choose lengths.

## A worked example

Let X be the change to the token scores and q the initial probabilities. If y is the observed token, the gain in its log probability is

    X[y] − log E_q exp(X)
      = (X[y] − E_q X) − KL(q || softmax(old scores + X)).

The first term measures the shift toward the target. The second measures how far the probability distribution moved. In the dot model, a single scalar applied to the first moment produced a target shift of 5.56 millinats and a KL cost of 11.76 on the next FineWeb batch. The loss rose by 6.21 millinats. AdamW’s coordinate scaling reduced the shift to 2.64 but cut the cost to 1.33. The gain was 1.31. Calculations use unrounded values.

[Finite softmax identity](Interaction.lean) · [Algebra of component attribution](Attribution.lean) · [Softmax audit](Interaction.audit) · [Attribution audit](Attribution.audit)

## Evidence and scope

- [One-step study](direction/REPORT.md) and [training study](training/REPORT.md) give the complete controls, thresholds, estimates and limitations.
- [Recreate the figure](bridge.py) with Python, NumPy and Matplotlib from [aggregate arrays](public.npz). From this directory run `python bridge.py`. The file includes paired probe differences, per-step training differences, block means and panel rates. It contains no text or weights.
- The two study folders include the training code and analysis for inspection. Running them requires the private preprocessed data and archived reference runs. The public files support aggregate verification and figure reconstruction.
- Both use one previously studied FineWeb training stream and previously opened evaluation panels. The observations share data across starts. This is a small-model optimization result. It establishes neither an advantage for radial attention nor an optimizer ranking at other scales.
