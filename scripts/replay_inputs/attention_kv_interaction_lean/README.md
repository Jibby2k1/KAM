# Local interaction of key and value changes in attention

At fixed incoming state and query, write a head read as \(R(p,V)=\sum_j p_j v_j\). The original and key-edited weights are \(p_0,p_1\). The original and edited values are \(V_0,V_1\). For the four local reads, Lean verifies

\[
[R(p_1,V_1)-R(p_1,V_0)]-[R(p_0,V_1)-R(p_0,V_0)]
=\sum_j (p_{1j}-p_{0j})(v_{1j}-v_{0j}).
\]

Only the edited value slots enter the sum. If the key intervention leaves the weights of those slots fixed, the interaction is zero. If all edited slots receive the same value increment, the interaction is that increment times the change in their total attention mass. Adding the same value to every slot gives zero interaction whenever the total mass is unchanged.

For a fixed linear readout, the scalar interaction magnitude is at most the sum of the absolute weight changes on the edited slots times the largest absolute readout of an edited value increment. Equal value-edit norms alone allow different interaction signs. In the checked two-slot example the weights change from (1/3, 2/3) to (2/3, 1/3). A value increment of 3 at the first slot produces interaction +1. The same increment at the second slot produces −1.

These conclusions apply to the immediate attention read with the specified weights and values. Earlier interventions can change a later layer's incoming representation. Nonlinear downstream computation and final token loss need separate interventions and measurements.

Use Lean 4.23.0 and built Mathlib 4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. The replay audits nine theorems and checks the identity independently with exact rational two-dimensional values.

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
```
