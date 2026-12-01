# Finite projected-path tail floor

Suppose that after time \(T\) the slope \(r_t\) is nonnegative and nonincreasing, the value coordinate satisfies \(y_t\le B\), and each step preserves the current-slope relation

\[
e_{t+1}+r_t y_{t+1}=e_t+r_t y_t.
\]

Define \(F_t=e_t+r_t y_t-Br_t\). Its exact increment is \((r_t-r_{t+1})(B-y_{t+1})\). Every increment is nonnegative, and \(F_t\le e_t\), so the finite telescope gives

\[
e_{T+n}\ge e_T+r_Ty_T-Br_T
\quad\text{for every }n\ge0.
\]

With the finish bound \(B\le e_T/\sqrt{\lambda}+y_T\), this yields \(e_{T+n}\ge e_T(1-r_T/\sqrt{\lambda})\). The floor is strictly positive if \(\lambda>0\), \(e_T>0\), and \(r_T<\sqrt{\lambda}\). The checked limit corollary rules out convergence of \(e_t\) to zero under those hypotheses. [Lean source](ProjectedTailFloor.lean)

The separate nonnegative energy comparison allows an inequality at each step. If \(E_{t+1}\le(1-\alpha_t)E_t\) with \(\alpha_t\le1\), then \(E_n\le E_0\exp(-\sum_{t<n}\alpha_t)\). Divergence of the accumulated strengths implies \(E_n\to0\). The proof compares the one-sided recurrence with an exact scalar product and reuses its verified envelope. [Scheduled scalar comparison](../scheduled_projected_read/README.md) · [Two-step energy companion](../two_step_projection_energy/README.md)

These statements are conditional on the stated scalar path laws. Applying the floor to a projected optimizer requires independently establishing the slope order, value bound, and step identity for its realized path.

## Verification

Lean 4.23.0 independently compiled all pinned source modules with warnings treated as errors. The eight-theorem report uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/projected_tail_floor/check.sh "$mathlib" "$lean" "$lake"
```
