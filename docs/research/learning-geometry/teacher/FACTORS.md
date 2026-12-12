# The two teacher edits are orthogonal in one geometry

Take a positive native token law p and a positive blended law q on the same finite vocabulary. Partition tokens into the visible distant set and its complement. Both groups must be nonempty. For a token i in group C, write r(C) = q(C) / p(C). The teacher that changes membership alone has m(i) = r(C)p(i). The teacher that changes the probabilities within each group has w(i) = q(i) / r(C).

**Exact on individual observations.** Multiplying the two edited probabilities gives m(i)w(i) = p(i)q(i). Taking logs shows that the two edits contribute additively to the teacher's log gain on each observed token. This statement requires neither an asymptotic approximation nor a correct model for the observations.

**Exact in the Fisher metric at p.** Write A = m − p and B = w − p. Because A(i)/p(i) = r(C) − 1 is constant inside each group, and w(C) = p(C),

$$
\langle A,B\rangle_p
=\sum_i \frac{A(i)B(i)}{p(i)}
=\sum_C [r(C)-1]\sum_{i\in C} B(i)=0.
$$

The same proof gives orthogonality of A and q − m. Consequently the squared Fisher norm at p of the complete probability displacement equals the squared norm of A plus that of q − m. This is an identity for the quadratic form at a fixed base point. A finite displacement norm differs from Fisher–Rao geodesic distance.

**The two gradient interventions can interact immediately.** Within C, the exact complete shift is q − p = A + r(C)B. For the equal mixture of copy gates, q = (1 − a)p + ac, with c supported on the remembered set S. Then B is zero off S, and r(S) = 1 + a(1 − p(S))/p(S) exceeds one whenever a is positive. So the complete teacher gives the within-group change a larger weight precisely where the model originally put little probability on S, for a fixed a.

For a common student logit vector, the gradient of the four-arm interaction in the training loss, both minus membership minus within plus self, is

$$
-0.25\,[q-m-w+p]_i=-0.25\,[r(C)-1]B(i)
$$

for a single token prediction before batch averaging. The hard-label contribution cancels. Thus additive teacher log gains and orthogonal displacements coexist with a nonzero gradient interaction **before the first optimizer step**. The student parameter Jacobian, clipping and AdamW can further change the geometry. A measured student interaction by itself cannot identify a unique source of coupling.

This derivation describes the probability laws used in the pilot. The numerical fixture checks the identities on generated distributions. No empirical success or causal independence is assumed.

## Formal scope

[Lean source](TeacherFactors.lean) · [Compiler and axiom audit](TeacherFactors.audit) · [NumPy fixture](factor_fixture.py)

Lean 4.23.0 with Mathlib 4.23.0 verified 13 statements for an arbitrary finite group. The results include mass preservation for each edited law, tokenwise log additivity, both orthogonality identities, the squared norm decomposition, and the interaction identity and its exact nonzero condition. The final statement treats the usual mixed cross-entropy score as an algebraic definition. It assumes a common student prediction and does not differentiate a neural network or model the optimizer. The fixture checks the probability identities and a finite-difference directional derivative on 400 generated rows. Warnings were treated as errors, and the audit found only standard axioms.
