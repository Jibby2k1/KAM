# The cost of one vocabulary bias across groups

Freeze every row's logits. Group $g$ fits an additive token bias $a_g$ on vocabulary $A_g$. A shared fit uses $b$ on vocabulary $S$. Every observed token must belong to its group's vocabulary and $A_g\subseteq S$. Give tokens outside a fit's vocabulary zero probability. This permits groups with different observed vocabularies and different numbers of rows.

Let $r_{gi}$ be the local softmax, $q_{gi}$ the shared softmax for the **same** row, and $n_g$ the vector of observed token counts. Define the local count residual $\delta_g=\sum_i r_{gi}-n_g$. With losses summed in nats, the exact identity is

$$
L_{\rm shared}(b)-\sum_g L_g(a_g)
=\sum_{g,i}D_{\rm KL}(r_{gi}\Vert q_{gi})
+\sum_g\langle\delta_g,b-a_g\rangle .
$$

**Why the correction appears.** The log ratio of the two predictions contains the change in log normalizers and the change in token bias. The likelihood averages that bias change using observed counts. KL averages it using the local predictions. Their difference gives the final term. Small count errors alone do not bound it if biases are large.

* When each local fit matches its own counts, every correction vanishes. The identity then holds for **any** shared candidate. A suboptimal shared fit can include extra fitting error.
* When the shared fit also matches counts pooled across groups, it minimizes the shared loss on $S$. With exact local matches the KL sum is the difference between optimal losses. The local losses equal their full-vocabulary infima. Vocabulary restriction permits exact zeros where finite logits alone cannot.
* An equivalent statement uses a nonnegative, row-normalized local table with exact group counts, supported on $S$, whose entropy lower bound attains the local optimum. The same KL identity then follows using that table. Feasibility alone certifies a lower bound. If it falls below the optimum by $d_g$, the KL sum overstates the shared candidate's cost relative to the separate optima by $\sum_g d_g$.

The direction of KL matters. Each local distribution has support contained in the shared distribution. Reversing the arguments can yield infinity. The result measures a log-loss difference under this restricted change to frozen logits. It does not establish mutual information, context learning or transfer. Losses are sums over rows. An equal-weight average of per-group means requires consistent reweighting of the fit and the comparison.

## Reproduction

[Sharing.lean](Sharing.lean) proves the correction, exact identity, dual-attainment form and optimality conditions. Use Lean 4.23.0 and built Mathlib v4.23.0 on LEAN_PATH. Run **bash proof.sh** from this directory if its parent contains GibbsRow.lean, Certificate.lean and Restriction.lean. Otherwise give the directory containing those files as the first argument, relative to this script or absolute. The script compiles copies in temporary storage. It checks 12 new theorems and rechecks the 32 certificate theorems with warnings as errors and standard axioms only.
