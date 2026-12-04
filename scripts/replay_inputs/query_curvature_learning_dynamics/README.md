# Learning a two-factor query on unseen magnitude combinations

With both factors on the query side, the quadratic head acquired strict binding sooner than the same-odd SiLU head. The primary SiLU-minus-quadratic difference in normalized held log-update accuracy area was **−4.16 percentage points [−5.66, −2.68]**. The contrast favored the quadratic head in all six paired seeds. At the sustained 90% development threshold, three pairs tied and quadratic reached the threshold earlier in the other three. Quadratic reached it at updates 96–128 and SiLU reached it at 96–192. [Frozen protocol](PROTOCOL.md) · [Complete receipt](results.safe.json)

![Paired learning curves for colocated and split factors](../../../docs/demo/media/query-curvature-learning-trajectories.png)

[Vector figure](../../../docs/demo/media/query-curvature-learning-trajectories.pdf)

| Factor placement and query head | Held log-update accuracy area | Held strict quartets at update 256 | Strict quartets at double nuisance |
| --- | ---: | ---: | ---: |
| Colocated affine | 0.000 | 0 / 1,152 | 0 / 1,152 |
| Colocated SiLU | 0.274 | 1,130 / 1,152 | 1,073 / 1,152 |
| Colocated quadratic | 0.315 | 1,147 / 1,152 | 1,067 / 1,152 |
| Split affine | 0.916 | 1,152 / 1,152 | 1,134 / 1,152 |
| Split SiLU | 0.909 | 1,152 / 1,152 | 1,128 / 1,152 |
| Split quadratic | 0.906 | 1,152 / 1,152 | 1,119 / 1,152 |

Removing the even component from either trained colocated head at update 256 left **0 / 1,152** strict quartets with the same weights. In the split condition, all three corresponding odd-only reads retained **1,152 / 1,152**. With the second factor in the key, affine dot already supplies multiplication across the query and key. With a fixed key difference, the query has to supply the interaction. For the quadratic activation $g(a)=a+a^2/2$,

$$\frac{g(u+v)-g(u-v)-g(v)+g(-v)}{2}=uv.$$

The exact construction uses four hidden rows and supplies a witness for the quadratic head’s product capacity. The trained head receives only rotated input features. Its score can differ from that construction. The held panels test new pairings of observed magnitudes with independently generated nuisance. The run uses six paired CPU seeds and one shared AdamW setting. It matches parameter count and data exposure and evaluates 14 fixed checkpoints for each of 36 fits. The bootstrap resamples the paired synthetic fit seeds. Double-nuisance endpoints are descriptive.

Lean also verifies the mixed contrast of the entire quadratic readout. With output weights $b_j$ and inward factor weights $w_{qj},w_{kj}$, the centered four-view score contrast is exactly $uv\sum_j b_j w_{qj}w_{kj}$. A nuisance offset shared across the quartet cancels from this contrast. The proof covers the mixed contrast, the shared odd map, the affine impossibility, and the split dot witness. Lean 4.23.0 compiled all eight statements with warnings treated as errors and the available Mathlib cache. [Proof](QueryCurvature.lean) · [Axiom audit](lean-audit.txt)

A follow-up replays the fixed SiLU weights through the same quadratic activation. It derives how a single unit’s finite contrast depends on the nuisance shift and measures how much of the quadratic contrast the SiLU checkpoints preserve. [Four-corner derivation and replay](SHIFT_CURVATURE.md)

A second prospective training comparison varies only the amplitude of the even component on twelve new paired seeds. Stronger curvature accelerates acquisition when both factors enter the query and slows it when the factors are split. [Amplitude protocol and results](GAIN_RESULTS.md)

A checkpoint audit evaluates the learned functions in the original cue geometry. All four colocated heads align closely with the local product by the final update. The SiLU finite interaction weakens as nuisance variance grows, with similar relative effects at both gain settings. [Function geometry and trajectory plots](GEOMETRY_RESULTS.md)

A separate matched comparison gives relatively more weight to the weakest corner of each quartet during training. Under doubled nuisance, the two nonlinear heads gain less than the prespecified two-point learning-curve target. [Joint margin objective and result](JOINT_MARGIN_RESULTS.md)

Run the exact generated comparison with Python 3.11, NumPy 2.4.6, PyTorch 2.10.0 and a fresh checkpoint directory. The result retains the full paired curves and all 504 checkpoint digests.

```sh
python3.11 -B scripts/replay_inputs/query_curvature_learning_dynamics/run.py \
  --output /path/to/fresh-results.json --checkpoints /path/to/new-checkpoints
```
