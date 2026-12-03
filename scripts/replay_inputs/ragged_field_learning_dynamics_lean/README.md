# When plain gradient descent learns a field contrast

E653 follows exact simultaneous gradient descent from zero on the E652 additive lookup task. Each clean training case supplies a finite bank containing its matching address, and each example has positive weight. The order and contents of the minibatches are arbitrary. The learning rate may vary, with positive rate and positive retention \(r_t=1-\eta_t\lambda\). For positive ridge this includes the intended range \(0<\eta_t\lambda<1\).

The checked recurrence for each matrix entry is
\[
M_{t+1,ij}=r_tM_{t,ij}+\eta_t D_{t,ij}(M_t),
\]
where \(D_t\) is the negative data gradient. The included, unchanged E652 Lean source checks the exact coordinate derivative. E653 derives the signs of \(D_t\) at every finite state from the strictly positive finite softmax weights and the gold-versus-rival use counts.

- A diagonal is positive at age \(n\) exactly when some batch \(t<n\) had a distractor that differed in that alias's requested field. The first such update makes the diagonal strictly positive. Later updates preserve the sign even during inactive exposure.
- A cross entry is nonpositive and is strictly negative exactly when some earlier fit rival used that cross mapping. An alias with no earlier discriminating batch has an entirely zero row.
- A held bank has strict target top-one at age \(n\) exactly when every rival differs in at least one field activated by then. The bank is fixed for this comparison and its target slot is included. Distinct physical slots can share a visible address and then tie. Strict success persists on the same bank. The theorem concerns signs at finite ages. Margin magnitudes can decrease.

On an inactive batch the entire row is multiplied by \(r_t\). At \(r_t=0\), corresponding to \(\eta_t\lambda=1\), the row is erased. At \(r_t<0\), a previously positive diagonal reverses sign. Both conclusions are checked on an actual two-batch clean-label example.

## Matched two-batch example

Every batch shows the same query \((A,B)\), one training case and two available addresses. Both histories start with \(\{(A,B),(A,A)\}\), activating only \(B\). One history repeats that bank. The other shows \(\{(A,B),(B,B)\}\) in the second batch, activating \(A\). On the common held bank \(\{(A,B),(A,A),(B,B)\}\), the repeat history retains a tie with \((B,B)\). The contrast history retrieves strictly. The same contrast history at the unit ridge step forgets \(B\) on the second batch. A larger step reverses the sign of that field and can make the former target lose.

The independent replay uses rate \(\log 2\). Exact relative softmax weights in the selected two-batch example are rational in these units. It checks the ordinary, repeat, unit-step and overstep trajectories without floating-point score comparisons. Separately it checks 1,024 synthetic two-batch histories using positive rational masses to exercise the abstract signed update law. That part probes 98,304 age-specific held hitting criteria. It is distinct from running a trainable model.

This extends E652's stationary completion to a finite-age statement. E648's nonrectangular mixed curvature does not affect the sign proof. Scope is exact plain GD with clean matched two-field addresses, positive example weights and a shared additive matrix. Adam, momentum, label errors, changing feature maps and finite-precision zero tests lie outside the argument.

## Replay

Use built Mathlib v4.23.0 at 37df177aaa770670452312393d4e84aaad56e7b6, Lean 4.23.0 and Python 3.10 or later.

    ./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3

The verifier compiles the pinned E652 dependency and the new module with warnings treated as errors, audits the 17 new public theorems against standard axioms, and regenerates the exact fixture. The unchanged E652 Lean source has SHA-256 eda80e43fbfba456a2d1b195cec9132100f799f8980e409c8fd02fe1eca2e68e.
