# A predictive trust region for a fixed evidence write

On 12 QMSum validation groups, a cap on how far the next-token distribution
can move improves reference likelihood over a fixed write strength. Its
advantage over a simpler state-norm cap remains unresolved. The result
isolates write strength by holding the reader, state direction and rank fixed.

| Contrast | Gain (nats per reference token) | Paired 95% | Positive groups |
| --- | ---: | ---: | ---: |
| Predictive KL vs. fixed strength | +0.0436 | [0.0162, 0.0696] | 10/12 |
| Predictive KL vs. state-norm cap | +0.0168 | [−0.0027, 0.0380] | 8/12 |
| Predictive KL vs. evidence-erased | +0.1433 | [0.0994, 0.1879] | 12/12 |
| State-norm cap vs. evidence-erased | +0.1265 | [0.0763, 0.1759] | 11/12 |
| Full strength vs. evidence-erased | −0.2236 | [−0.5337, 0.0354] | 6/12 |

The signed rank-16 basis came from 18 training groups. Another 18 training
groups selected the fixed strength (0.25) and the predictive KL cap
(0.16 nats). The state-norm threshold matched the KL rule's mean
strength on those fitting groups. Mean strengths on validation were
0.706 for KL, 0.667 for state norm, and 0.250 for fixed. The validation
groups were previously used to qualify native evidence sensitivity and were
new to this strength comparison. The registered gate required positive
paired lower bounds against both strength controls. It failed.

## What predictive KL measures

Let $p$ be the prediction before the write, $u$ the proposed
logit change, and $q_a=\operatorname{softmax}(\log p+a u)$.
The KL cost depends on the entire vocabulary:

$$
D_{mathrm{KL}}(p\Vert q_a)
= \log\mathbb{E}_p[e^{a u}] - a\mathbb{E}_p[u].
$$

Its second derivative is $\operatorname{Var}_{q_a}(u)$. The first
derivative vanishes at zero, so the cost is nondecreasing for positive
strength. This makes exact bisection possible without looking at the
reference token. Near zero the cost is half the strength squared times
$\operatorname{Var}_p(u)$. A uniform logit shift has zero cost because
it leaves every probability unchanged. A Euclidean norm in the reader's
state coordinates has no such guarantee.

The exact gain on a reference token $y$ is
(a(u_y-\mathbb{E}_p[u])-D_{mathrm{KL}}(p\Vert q_a)).
The cap controls the second term. A writer still has to learn a direction
that makes the first term positive. The experiment supplies that direction
from paired intact and erased states, so it is a mechanistic intervention.
Its score uses teacher-forced references.

[Earlier dose experiment and Lean log-partition bound](QMSUM_ACCESS_AND_DOSE.md) ·
[Aggregate data and bootstrap receipts](qmsum-predictive-trust-region.json)

HiPerGator jobs 55199947, 55199948, 55199949 and 55200021 ran fit,
locking, validation and the paired report.
