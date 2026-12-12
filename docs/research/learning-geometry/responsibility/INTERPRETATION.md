# Why a useful decoder can look worse on its own

At one fixed prefix, suppose two tokens are equally likely. A decoder that gives the first token probability 1/2 is already right. A fixed memory always gives that token probability one. Mixing in one third memory raises the final prediction to 2/3. The best decoder for this combined system must therefore lower its own forecast to 1/4.

| Decoder choice | Decoder probability | Combined probability | Standalone excess loss | Combined excess loss |
|---|---:|---:|---:|---:|
| Fit the decoder alone | 1/2 | 2/3 | 0 | 0.05889 |
| Fit for the mixture | 1/4 | 1/2 | 0.14384 | 0 |

Loss is expected natural log loss per target above the true entropy. In this example the joint gain is log(9/8)/2 and the standalone cost is log(4/3)/2. The best possible true prediction stays at 1/2. The example shows why the decoder can specialize to compensate for a fixed memory even when it started perfectly calibrated. It establishes no benefit over an already calibrated standalone predictor.

## How the gradient creates this incentive

Condition on a prefix and observe one target token. Let p be its decoder probability, c its copy probability and a the fixed copy weight. The deployed probability is q = (1−a)p + ac. Along any differentiable scalar decoder path with p and q positive,

    d(−log q) = r d(−log p),        r = (1−a)p / q.

The factor r is the decoder's posterior responsibility for that token under the mixture. With 0 < a < 1 and p > 0, a miss (c = 0) keeps the full gradient and a hit (c > 0) gives 0 < r < 1. At a = 0 the gradient is unchanged. When the outcome law equals the mixture, its mean responsibility is 1−a. This expectation generally changes under another target law.

At the calibrated starting point in the table, the hit receives weight 1/2 and the miss receives weight one. The expected decoder-only Bernoulli logit gradient is zero. The corresponding combined gradient is +1/8, pushing the first-token logit down. At decoder probability 1/3 the losses have strictly opposite derivative signs. A gradient step that improves one will harm the other locally.

For a frozen or detached responsibility evaluated at the current probability, r times the decoder loss gives exactly the joint first derivative at that point. Differentiating through r in the product introduces an additional term. A stale weight, a nonconstant gate, or a memory component that shares live decoder parameters also needs separate analysis. Replacing a batch mean with division by the sum of the responsibilities changes the step size. Equal per-example first derivatives alone establish no multi-step optimizer equivalence.

## The constrained solution

Write t for the true first-token probability. At 0 < a < 1, the attainable mixture probabilities form [ac, 1−a+ac]. The unique minimum expected joint loss over closed decoder probabilities is obtained by clipping (t−ac)/(1−a) to [0,1]. For a target strictly inside the attainable interval, the mixture matches t exactly. Whenever c differs from t, that decoder is strictly worse in isolation than using t. A clipped boundary optimum can require an infinite logit. The real-valued comparisons assume finite scored log losses.

The proof differentiates the decoder with memory and gate fixed. Earlier MixtureCurvature and CueFiniteFisher results varied the gate or studied its information with component laws fixed. This certificate addresses the complementary decoder gradient, a strict constrained optimum, and the possibility of a reversal between joint and standalone risks.

## Audit boundary

[Lean source](DecoderResponsibility.lean) · [Compiler and axiom audit](DecoderResponsibility.audit)

The certificate covers the deterministic identities and binary population risks. It assumes fixed causal side information and does not prove causal provenance, training convergence, a particular model implementation, generalization, or any experiment output. Empirical attribution requires both standalone and combined held loss under matched controls. A standalone loss increase by itself cannot identify productive compensation.

The proof is self-contained apart from Lean 4.23.0 and Mathlib v4.23.0. Run the source with warnings as errors in that environment. The local audit script checks the source digest, theorem list and axiom output.
