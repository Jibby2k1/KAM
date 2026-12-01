# Train a factored copy address with a broad-to-narrow schedule

Optimize the same 11 additive query offsets under three retrieval-width schedules. Every train row provides a known two-digit code, candidate context symbols and an observed answer. Fifteen percent of answers are replaced uniformly with a different symbol. All arms share the same 96 independent streams, 16 rows per known code, starting values, 1,024 Adam updates, regularization, and candidate support. During fitting, the objective is the empirical observed answer mass. The empirical updates use observed answer matches. Numeric target addresses are used to grade the output. Evaluate the learned address by rounding to a permitted integer lag. [Protocol](protocol.json) · [Aggregate learning and test metrics](aggregate.json)

| Retrieval schedule | Final known address accuracy | Novel all eight exact | Novel answer accuracy |
| --- | ---: | ---: | ---: |
| Fixed narrow | 32.34% | 0/96 | 18.90% |
| Fixed wide | 5.60% | 0/96 | 27.42% |
| Broad, then narrow | 84.42% | 37/96 | 85.30% |
| Direct three-corner estimator | — | 96/96 | 100.00% |

The registered broad-to-narrow versus fixed-narrow effect is **+38.54 points [29.17, 48.96]** in all-eight exact recovery and passes the known accuracy floor. The narrow trajectory flattens near 32% known exact addresses. Almost all of the broad-to-narrow gain appears after the distribution tightens. The held-out test checks 128 fresh clean answers per novel code and stream. Preactivation center offsets sometimes move outside the candidate range and the stated nearest address guard clips them.

The objective averages the assigned probability and the data generate independent symbol distractors. It tests optimization within a deliberately factored address reader. The direct estimator uses the same data and is the stronger known comparator at this budget. The analytic gradient matches the finite-difference fixture within $9.48 \times 10^{-12}$. [Noise and symmetry proof](../noisy_address_mass_lean/README.md) · [Direct estimator](../generated_delay_completion/README.md)

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tool=scripts/replay_inputs/factored_address_soft_optimization
PYTHONPATH=scripts/replay_inputs/generated_delay_completion python3.11 -B "$tool/optimizer.py" --output "$WORK/aggregate.json"
cmp "$WORK/aggregate.json" "$tool/aggregate.json"
python3.11 -B "$tool/plot.py" --output "$WORK/factored-address-warmup.png"
~~~
