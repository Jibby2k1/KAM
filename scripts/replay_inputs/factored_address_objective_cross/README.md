# Does the broad-to-narrow schedule help under answer log loss?

On 96 fresh independent streams, cross fixed narrow versus broad-to-narrow weighting with two objectives. Every row supplies an eight-symbol context, a known high/low code and an observed answer that is wrong with probability 15%. The additive 11-parameter reader and optimizer are matched across arms. Mix 2% uniform answer probability into every output distribution. One objective averages the assigned probability. The other averages its negative log over individual rows. Seal all four fits before generating clean held-code contexts. [Registered protocol](protocol.json) · [Fit seal](receipts/fit-seal.json)

| Objective | Radius schedule | Known exact address | All eight novel addresses | Novel answer exact | Novel answer-token PPL |
| --- | --- | ---: | ---: | ---: | ---: |
| Probability | Fixed narrow | 31.12% | 0/96 | 18.27% | 31.189 |
| Probability | Broad to narrow | 82.12% | 31/96 | 83.20% | 3.719 |
| Log loss | Fixed narrow | 30.64% | 0/96 | 21.78% | 24.869 |
| Log loss | Broad to narrow | 100.00% | 95/96 | 99.89% | 2.042 |
| Direct three-corner estimate | Exact typed read | — | 96/96 | 100.00% | — |

The registered log-loss schedule effect is **+98.96 points [96.88, 100.00]**, passing the positive interval and known-code floor. The fresh probability objective repeats a smaller **+32.29 [22.92, 41.67]**-point schedule gain. The paired objective-by-schedule interaction is **+66.67 [57.29, 76.04]** points in this experiment. Test-token perplexity refers to the conditional eight-symbol answer distribution, computed at a common final width. It isolates the addressed copy step. The stronger direct estimator works on the same exposures and retains the 96/96 reference.

Finite differences check both gradient paths, including rows with no candidate carrying the observed symbol before the uniform mixture. Maximum absolute errors are $4.62\times10^{-12}$ and $3.66\times10^{-11}$. All outcomes concern an explicit additive address representation and separate generated contexts. [Full metrics](receipts/aggregate.json) · [Prior probability-only test](../factored_address_soft_optimization/README.md)

## Replay

Use Python 3.11, NumPy 2.4.6 and one BLAS worker. Only safe source and aggregate commitments are included. Independent re-execution creates its own private weights and score files outside the repository.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=scripts/replay_inputs/factored_address_soft_optimization:scripts/replay_inputs/generated_delay_completion
tool=scripts/replay_inputs/factored_address_objective_cross
python3.11 -B "$tool/objective_cross.py" fixture
python3.11 -B "$tool/objective_cross.py" fit --work "$WORK"
python3.11 -B "$tool/objective_cross.py" evaluate --work "$WORK"
cmp "$WORK/aggregate.json" "$tool/receipts/aggregate.json"
~~~
