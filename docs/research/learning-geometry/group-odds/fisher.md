# What changes when a probe steers a prediction?

A model gives four tokens equal chances. Two tokens, A and B, have never appeared in this prefix. C and D have appeared. Imagine steering the model to expect a new token. **Can that make the right new token less likely?**

![Probability of a new token and the share of A within the new group under three edits](example.png)

Add a multiple t of one of these vectors to the four logits. The table shows predictions at t = 1.

| Edit to A, B, C, D | Initial log-odds slope | Fisher energy | Chance of any new token | Chance of B |
|---|---:|---:|---:|---:|
| (1, 1, 0, 0) | 1 | 0.25 | 73.11% | 36.55% |
| (2, 0, 0, 0) | 1 | 0.75 | 80.75% | 9.63% |
| (1, −1, 0, 0) | 0 | 0.50 | 60.68% | 7.23% |

The first two edits start by moving new-token odds at the same rate. The second spends two thirds of its local energy separating A from B. If the target is B, its probability drops from 25% to 9.63% even as the model becomes more confident that the target is new.

The third edit raises A as much as it lowers B. The initial changes cancel. At a finite step the unnormalized new weight grows by a factor of (exp(t) + exp(−t))/2. At t = 1 its logarithm is 0.43378 nats. This shift comes entirely from changing the relative probabilities of A and B. The orange and green curves coincide on the right because both increase the A-versus-B logit gap by 2t.

## First principles

Fix the prefix and partition the vocabulary into new IDs and familiar IDs, using all visible tokens including the latest input. Let m be the initial probability of the new group, strictly between zero and one. Write p and q for the two normalized conditional distributions, positive on their respective finite supports. Let x and y be the two pieces of a proposed logit edit d.

Within the new group define Zₙ(t) = Σᵢ pᵢ exp(t xᵢ). Define Z𝒻 similarly. After editing, the probabilities conditional on being new are pᵢ(t) = pᵢ exp(t xᵢ)/Zₙ(t). The new-to-familiar odds become

    O(t) = m Zₙ(t) / ((1−m) Z𝒻(t)).

Differentiating log O at zero gives D = Eₚ[x] − E_q[y]. The derivative of a token's log probability equals its edit minus the vocabulary-wide mean edit. Averaging the square of this derivative under the original model gives the categorical Fisher energy F. To split this quantity, subtract each group's mean from its edits, then add back the difference between that mean and the global mean. Each within-group residual averages to zero, eliminating both cross terms. The result is

    F = m(1−m) D² + m Varₚ(x) + (1−m) Var_q(y).

For a prescribed slope D, the first term is the **smallest attainable energy**. Adding D to every new logit and zero to every familiar logit attains it. Equality requires constant edits inside both groups. Only the common shift of all logits remains arbitrary. Equivalently, the minimum is attained exactly when the two conditional distributions remain unchanged at any one nonzero step. These edits preserve them at every step.

## Finite steps

Taking the expected log ratio of the old and edited new conditionals gives KL(p ‖ p(t)) = log Zₙ(t) − t Eₚ[x]. The corresponding familiar identity yields

    log O(t) − log O(0) = t D + KL(p ‖ p(t)) − KL(q ‖ q(t)).

The Fisher split is exact for the local quadratic form applied to any finite vector. The odds identity is exact for the actual finite step. Both KL terms can be large and cancel. Agreement with the linear prediction alone cannot establish a pure group edit.

## Verification and limits

[GroupFisher.lean](GroupFisher.lean) verifies the derivative identities, weighted variance decomposition, lower bound, attainability, equality cases, conditional invariance, exact odds and finite KL identities. The four calculus helpers come from the earlier temperature proof. This is an application of the law of total variance and exponential tilting. The finite toy numbers were checked separately in [example.py](example.py) and [example.csv](example.csv). No trained probe, observed prediction gain, hidden-state accessibility or transfer follows from the theorem.

Run `sh fisher.sh` with Lean 4.23.0 and Mathlib v4.23.0 on the environment paths. The script treats warnings as errors and compares the axiom dependencies of all 23 theorems against the standard propext, Classical.choice and Quot.sound list. See [the audit](fisher-audit.log). The figure uses NumPy and Matplotlib.
