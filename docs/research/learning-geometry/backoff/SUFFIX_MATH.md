# Why a longer match can hurt

Imagine that the earlier page contains the phrases “in the morning”, “the garden” and “the garden” again. Suppose those are the only three occurrences of “the”, and each word here is a single token. The current prefix ends in “in the”. A lookup keyed only by “the” puts one third of its vote on “morning” and two thirds on “garden”. The longer key puts its entire vote on “morning”.

Let the frozen decoder assign 0.10 to “garden” and let memory get a share of 0.20. If “garden” comes next, one-token copy assigns $0.8(0.10)+0.2(2/3)=0.2133$ while the longer key assigns only 0.08. The extra specificity costs $\log(0.2133/0.08)\approx 0.981$ nats on that example. A target outside the page receives the same penalty under either rule, $-\log(0.8)\approx0.223$ nats relative to the decoder.

## Solve for the blend

Denote the one-token vote by C and the longer vote by L. Let p be the decoder and a its fixed memory share. For a row with known target y the endpoint probabilities are

$$
B=(1-a)p(y)+aC(y),\qquad E=(1-a)p(y)+aL(y).
$$

Both are positive since $p(y)>0$ and $0\le a<1$. A fraction u on the longer rule gives $P(u)=(1-u)B+uE$. Summing over a fixed group of fit rows gives

$$
F(u)=\sum_i\log P_i(u),\qquad
F'(u)=\sum_i\frac{E_i-B_i}{P_i(u)},\qquad
F''(u)=-\sum_i\left(\frac{E_i-B_i}{P_i(u)}\right)^2.
$$

The score is nonincreasing. If it starts nonpositive, choose zero. If it ends nonnegative, choose one. Otherwise bisect the score to locate its unique zero. The implementation uses 50 bisections. Flat groups keep the parent weight, with zero at the root. Small subgroups also keep the parent. That safeguard is a design choice, outside the optimality theorem.

There is also a direct finite proof. For any competing fraction v,

$$
F(v)-F(u)=\sum_i\log\frac{P_i(v)}{P_i(u)}
\le (v-u)\sum_i\frac{E_i-B_i}{P_i(u)}.
$$

The inequality follows from $\log z\le z-1$. At an interior zero or an endpoint satisfying the appropriate sign, the right side is nonpositive. This certifies the real-valued optimum of one fit group. It does not promise that the estimate holds on new data, or that maximizing fit loss reduction at one memory share optimizes predictions after recalibration.

## Separate the amount copied from the token choice

Let G(rule, schedule) be the gain over the decoder, so a larger gain means lower loss. Denote the original one-token schedule by c and the longer schedule by l. The earlier comparison measured $G(L,l)-G(C,c)$. It changed two things at once.

* The lookup contribution averages $G(L,c)-G(C,c)$ and $G(L,l)-G(C,l)$.
* The mass contribution averages $G(C,l)-G(C,c)$ and $G(L,l)-G(L,c)$.

Adding cancels the crossed terms exactly. The effects are averages of the two possible orders for changing the rule and the schedule. They can differ between orders. The primary experiment fixes c so only the vote changes.

For every observed target a sparse implementation needs just the matching slot counts and the number of those slots returning y. For the disagreement feature it also collapses repeated token identities before computing total variation. The lookup never needs a dense memory-vocabulary tensor. The decoder still computes its ordinary vocabulary probabilities.

[Lean source](SuffixMix.lean) · [Compiler and axiom audit](SuffixMix.audit) · [NumPy implementation](suffix_backoff.py)

Lean 4.23.0 with the matching Mathlib release verified nine statements about the probability identity, the absence penalty, monotonicity of the algebraic score, the tangent bound and global optimality from a sign certificate. The compiler treated warnings as errors. Only standard axioms appear. The calculus above is an explanatory derivation. The certificate uses finite algebra and an inequality for the logarithm, with no claim of machine verification for the floating-point program.
