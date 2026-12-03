# E675 · Balanced rival assignment controls initial score direction

Fix an even finite set of two-query fit gadgets and the initial score parameters. In gadget $i$, the row-rival and column-rival assignments match the complete additive query, gold and negative exposure totals. They can still supply different initial descent vectors $d_{Ri}$ and $d_{Ci}$ because the negative goes with a different query. Define

$$
c_i=(d_{Ri}+d_{Ci})/2,\qquad h_i=(d_{Ri}-d_{Ci})/2,\qquad C=\sum_i c_i.
$$

A balanced schedule picks exactly half of the gadgets for the row assignment. The complement swaps the assignments. With $s_i=+1$ for row and $s_i=-1$ for column,

$$
D_s=C+\sum_i s_i h_i,\qquad D_{-s}=C-\sum_i s_i h_i.
$$

The shared term and all additive per-gadget quantities matched between assignments are invariant. If a study averages gradients with a common divisor, all displayed gradient quantities use that same divisor.

## Sharp finite selection

For a fixed score direction $a$, let $z_i=\langle a,h_i\rangle$. Putting the plus signs on the largest half of $z_i$ maximizes the signed projection $S=\sum_i s_i z_i$. The signed projection is twice the sum of selected scores minus the sum of all scores. Swapping a selected lower score with an excluded higher score strictly helps. Conversely, with no such crossing, the competitor can only swap selected scores for weakly smaller scores. Every optimizer obeys this condition. The maximizing assignment is unique exactly when the cutoff is strict. A tie with a particular maximizer holds exactly when every exchanged pair of scores is equal. A fixed gadget identifier can resolve the tied choices before evaluation.

The tight complementary contrast is $2S$. In a nonempty balanced universe, its maximum is positive exactly when the projected gadget values vary. If $a$ is orthogonal to $C$, the two schedules' own initial projections are opposite. One can obtain the orthogonal direction by mapping an externally specified axis $b$ to $b-\langle b,C\rangle C/\langle C,C\rangle$, using $b$ when $C=0$. A resulting zero axis or constant projected gadget profile provides no signed design contrast. The full gradient can still have a component parallel to $C$.

## Exact checks and evidentiary scope

Four invented two-query rectangles keep the exact same gold and negative occurrences with a crossed assignment. At equal zero baseline logits their logistic initial descent yields common vector $(10,0)$. The balanced schedules project to $+6$ and $-6$ on the orthogonal second axis. The same two schedules give equal positive scores on another possible held axis and reverse order on the opposite axis. A separate strictly convex quadratic example uses a single common Hessian for both schedules. The projected plus-minus contrast starts at $+12$ and equals $-4$ at the exact minimizers. An independent postselection fixture makes a retrospectively signed comparison look positive on every selection case while its expected effect on an independent signed comparison is exactly zero.

These statements certify the one-step design at a fixed initial parameter point, in a fixed representation and weighting. Orientation can be chosen from a predeclared fit-visible score direction with a meaningful repeated role semantic. The exact optimizer would also maximize an accidentally predictive direction or an axis built from held labels. Freeze the axis, sign, gadget roster and observation assignment before independent scoring. Held complete-bank ranking and statistical transfer require their own experiment. A larger initial projection alone gives no guarantee about a later optimizer state or a native role.

UniformReadDrift and E561 already use the finite cardinality exchange principle. E577 treats fractional and integer quota selection for ridge bounds. E670 decomposes fixed observed IM-TQA fit gradients into common and specialist directions. The application here concerns the exact attainable complementary signed schedule, optimizer ties, the orthogonal nonzero criterion, and explicit learning counterexamples. No IM-TQA examples, model output or protected score are used.

## Replay

Use Lean 4.23.0, built Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6`, and standard-library Python 3.11.

    ./check.sh /path/to/mathlib /path/to/lean/bin/lean python3.11

The independent rational fixture enumerates 819 score rosters and 15,084 assignments, then verifies the four gadgets and failure examples. The Lean audit covers all 21 public theorems. The proof file and fixture use no external datasets.
