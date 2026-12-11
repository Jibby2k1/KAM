# When an evidence writer cannot tell two reads apart

A selective evidence writer should change its prediction when it reads
relevant information. With an unrelated read, the recent-context
prediction provides a reference to return to. A loss can encode this
as ordinary next-token cross-entropy on the authentic read and a
predictive KL penalty toward the context-only model on the unrelated
read.

Let $t$ be the true next-token distribution after authentic evidence
and $p_0$ the frozen context prediction. If both reads produce
identical features and the writer is deterministic, they produce
the same prediction $q$. For a nonnegative anchor weight $w$, the
two-term objective is

$$
\operatorname{CE}(t,q)+wD_{\mathrm{KL}}(p_0\Vert q)
=(1+w)\operatorname{CE}\!\left(\frac{t+w p_0}{1+w},q\right)-wH(p_0).
$$

The right-hand side follows by collecting the coefficient of each
$-\log q_i$. Over strictly positive categorical distributions, the
unique optimum is the mixture $(t+w p_0)/(1+w)$. Each coordinate's
evidence correction relative to $p_0$ is therefore multiplied by
$1/(1+w)$. This is a statement about the unrestricted optimum for a
collision at a fixed context. A restricted writer may fail to
realize even that mixture.

| Anchor weight | Optimum probability of a token whose probability is 20% from context and 80% with authentic evidence |
| ---: | ---: |
| 0 | 80% |
| 0.5 | 60% |
| 1 | 50% |
| 3 | 35% |

When the two reads can produce independent predictions, the same
objective instead permits $t$ on the authentic read and $p_0$ on the
unrelated read. The consequence for design is measurable. A strong
anchor and many unresolved collisions can suppress evidence use even
when the output layer can represent the desired edit. Measure the
read's recovery and distinguishability alongside its predictive gain.

Lean 4.23.0 checks the objective identity, normalization, coordinate
shrinkage, strict propriety of categorical log loss for positive
probabilities, and uniqueness of the collision optimum. The compiler
audit reports only standard axioms.
[Lean proof](AnchoredEvidence.lean) · [Compiler and axiom audit](AnchoredEvidence.audit.txt)

The held QMSum writer experiments motivate this question. Their
split writer responds to removing the branch, while its contrast
between the retrieved text and the same-budget sham is uncertain.
[QMSum interventions](QMSUM_LEARNED_WRITER.md)
