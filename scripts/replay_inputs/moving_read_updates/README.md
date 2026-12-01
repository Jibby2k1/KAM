# Test retention when the protected read moves during training

Use a fixed new scalar read on 64 stored values. The old read begins at fixed historical coefficients and then rotates by a scheduled angle on a fixed plane, or precesses around its starting direction. Five plain-gradient arms share the starting values, unit new target shift, step, and realized path. They update normally, protect the current old coefficients, protect the historical coefficients, protect both, or protect both with a corrective update to restore the current read of the original values. [Locked grid and eight seeds](protocol.json)

The two old metrics ask different questions. **Historical drift** evaluates the immutable original read at current values. **Live weight drift** evaluates each new read on current values relative to that same read on the original values. The old score can also move because the read changes even if the values stay fixed. The exact finite differences divide these effects and recover all measured endpoint scores. [Ten Lean statements and exact switch example](../moving_read_drift/README.md)

In the registered precessing case, the initial old–new inner product is **0.875**, and the eventual maximum old angle is **0.2 radians**. The table reports the median over eight seeds. Drift columns give the maximum absolute value reached on each path before computing the median.

| Update rule | Steps to first 1% of new residual | Historical drift | Live weight drift |
| --- | ---: | ---: | ---: |
| Native | 3 | 0.8750 | 0.9345 |
| Protect current read | 22 | 0.02236 | 0.3478 |
| Protect historical read | 23 | <0.0001 | 0.3283 |
| Protect both at each gradient update | 28.5 | <0.0001 | 0.3055 |
| Protect both and correct accumulations | 57 | <0.0001 | 0.0208 |

The registered historical drift criterion passes. Protection of only the current read does not guarantee preservation of the historical read. Joint protection keeps that fixed historical read unchanged. Newly encountered read vectors still see accumulated changes from earlier directions. The correction brings the current read back to its original-values score before updating at each step. Between steps, a new coefficient still exposes some drift. The corrective path adds median **6.37** in cumulative correction norm and takes about twice as many new gradient updates as simple joint projection in this cell. All eight seeds reach the threshold in each primary arm. Across the full **1,600** generated trajectories, **57** did not reach 1% by 256 updates. The maximum error in the exact endpoint decompositions is **2.89 × 10⁻¹⁵**. [All outcomes](../../../results/general_benchmarks_evidence_loss/ld-generated-moving-read-updates.json.gz)

The experiment measures fixed new coefficients and scheduled old weight changes. Learned keys, stochastic optimization, and changing targets require separate evidence.

~~~sh
python3.11 -B scripts/replay_inputs/moving_read_updates/verify_public.py
OPENBLAS_NUM_THREADS=1 python3.11 -B scripts/replay_inputs/moving_read_updates/run.py "$OUTPUT"
~~~
