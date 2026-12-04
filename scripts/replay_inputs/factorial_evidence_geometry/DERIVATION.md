# When an evidence direction survives an independent edit

The Natural Questions archive used three texts. Let $I$ be intact, $R$ have the annotated witness removed, and $S$ have a disjoint editorial sham. At a fixed model site, the reported contrasts were $S-R$ and $I-S$. They share $S$ with opposite signs. A high unsigned overlap or a negative cosine is compatible with a response to shared editing geometry. [Observed write geometry](../nq_shared_evidence/RESULT.md)

A new design could include a fourth text $B$ with both disjoint edits installed at the same positions. All four activations are in the same residual coordinates of the same model fit. The evidence edit has conditional contrasts
\[
e_0=I-R,\qquad e_1=S-B.
\]
The editorial edit has contrasts $n_0=I-S$ and $n_1=R-B$. The interactions agree, $e_0-e_1=n_0-n_1$. The contrasts use the original prompt in each of the four forward passes. This algebra also applies if the recorded quantity is an answer score instead of a vector. Its experimental use requires the same verified target, positions and independently nominated edit intervals across the four texts. The fourth text can itself introduce additional linguistic interactions, which must be reported.

Let $m=(e_0+e_1)/2$ be the mean and $j=(e_0-e_1)/2$ be half their interaction. The two evidence responses are $m+j$ and $m-j$. Within any real inner product space,
\[
\|e_0\|^2+\|e_1\|^2=2(\|m\|^2+\|j\|^2),\qquad
\langle e_0,e_1\rangle=\|m\|^2-\|j\|^2.
\]
When $\|j\|<\|m\|$, both responses are nonzero and
\[
\cos(e_0,e_1)\ge\frac{\|m\|^2-\|j\|^2}{\|m\|^2+\|j\|^2}.
\]
The denominator bound follows from the arithmetic mean of the two squared lengths. Equality holds when $m$ and $j$ are perpendicular. For example, if the half-interaction is at most a third the size of the mean, the cosine is at least **0.80**. Small interaction can coexist with two small effects, so a study should also report raw effect size and the fraction of usable families. The bound concerns orientation at this site on these two edited contexts. A later causal test must check whether that orientation affects the answer. [Five Lean statements](FactorialDirection.lean) · [Axiom audit](types-axioms.txt)
