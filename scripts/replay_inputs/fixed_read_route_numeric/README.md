# Numerical witnesses for the fixed-read route certificate

The replay compares three trajectories for rank-one least squares in Float64. One uses the closed form. A second recomputes the residual and steps directly with a fixed read. The third recomputes the affine scores and exact top-k at every step and switches to a different rank-one read when the selected set changes. The 504 locked generated cases vary six seeds, three state and candidate widths, seven signed shrink factors, and four score layouts. Seven explicit controls cover endpoint ties, hidden crossings and subsequent residual convergence. [Frozen protocol](protocol.json), [Lean theorem and assumptions](../fixed_read_least_squares/README.md)

| Cases | True selected set stayed | False acceptances from initial/final margins alone | Stable cases the Lean sign condition leaves outside its domain |
| --- | ---: | ---: | ---: |
| 288 nonoscillating | 106 | 0 | 0 |
| 216 oscillating | 70 | 75 | 70 |

The largest scaled difference across iterates, residuals, score vectors and cumulative path lengths was **8.10 × 10⁻¹⁵**, within the prespecified **5 × 10⁻¹²** threshold. Direct fixed and routed paths were bitwise equal through the first changed selection, inclusive. Every crossing had a distinct routed state on the next update. The two endpoint checks agreed with true selected-set retention on every admitted nonoscillating case. The deterministic endpoint-tie control kept the same index while strict certification rejected equality. [Numeric outcome](../../../results/general_benchmarks_evidence_loss/ld-fixed-read-route-numeric-summary.json.gz)

The oscillating rows show both sides of the scope limit. Applying the unchecked horizon-endpoint test there yields false acceptances. Restricting certification to nonnegative shrink is safe but leaves stable oscillating traces outside its scope. On the locked negative-shrink cases an additional numerical check at steps zero and one classified all 216 cases. For the tested recurrence with \(-1<q<0\), \(1-q^t\) is largest at \(t=1\) and smallest at \(t=0\). Affine margins are linear in this displacement. The earlier Lean source certifies the nonoscillating case. These generated cell frequencies describe this deliberately varied panel.

In the hidden-crossing control the nominal gaps are **1.0, −0.35, 0.325**. At step two the actual rerouted state is **−0.75**, while the fixed path gives **0.25**. The routed path later settles at a different target. In the separate crossing-and-return control the path switches at step one, returns to its initial support at step four, and still approaches zero old residual. Finite support retention and eventual residual convergence are distinct conditions.

## Reproduce

The standard-library verifier checks the archived source and both digests, then recomputes the acceptance counts and thresholds. A second run with a different Python hash seed reproduced all fixture hashes and outcome bytes. To regenerate, use Python 3.11, NumPy 2.4.6 and threadpoolctl 3.8.0. The runner uses one BLAS thread and authenticates the prior Lean source. Set `work` to a fresh directory. [Independent replay](../../../results/general_benchmarks_evidence_loss/ld-fixed-read-route-numeric-verification.json)

```sh
replay=scripts/replay_inputs/fixed_read_route_numeric
python3.11 -B "$replay/verify_receipt.py"
python3.11 -B "$replay/run.py" freeze --repo . --work "$work"
python3.11 -B "$replay/run.py" run --repo . --work "$work"
python3.11 -B "$replay/verify_receipt.py" --replay "$work"
```
