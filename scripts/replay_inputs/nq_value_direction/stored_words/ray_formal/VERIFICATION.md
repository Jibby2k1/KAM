# What changes along a stock-anchored answer-likelihood ray?

At a fixed supplied-answer token and context, write its log probability as the gold logit \(Y\) minus \(N\), the log-sum-exp of vocabulary logits. Starting each sign from the same stock \(Z_0\), interpolate to its own issued endpoint \(Z_\pm\) by \(Z_{\pm}(t)=Z_0+t(Z_\pm-Z_0)\). At \(t=0\) both paths equal stock. At \(t=1\) they equal their respective endpoints. [Lean source](OracleRayScore.lean)

For each quantity \(F\in\{Y,N,Y-N\}\), use its central difference \(O_F(t)=[F(Z_+(t))-F(Z_-(t))]/2\) and its own first-order coefficient \(D_F=O'_F(0)\). The derivative and remainder decompose exactly per token,

\[
D_{Y-N}=D_Y-D_N,\qquad
O_{Y-N}(t)-tD_{Y-N}
=(O_Y(t)-tD_Y)-(O_N(t)-tD_N).
\]

The identities survive any fixed token average. Writing the represented half chord \(o=(Z_+-Z_-)/2\) and midpoint drift \(b=(Z_++Z_-)/2-Z_0\) makes the signed offsets \(b+o\) and \(b-o\). For the scalar cubic \(c+az+qz^2+kz^3\), the exact odd remainder is \(2q t^2 b o+k t^3(3b^2o+o^3)\). With an exact midpoint at stock it reduces to \(k t^3o^3\). A represented midpoint drift can therefore restore an order-two odd term. The scalar identity illustrates the distinction and does not assume a cubic suffix model.

## Softmax alone can compress a positive odd effect

Let the gold-vs-competitor margin be exactly affine on a symmetric path, \(m\pm s\) at matched endpoints with \(s>0\). The binary gold log probability is \(f(m)=-\log(1+e^{-m})\), with slope \(f'(m)=1/(1+e^m)\). If \(q=e^m\) and \(u=e^t\), the derivative of the odd response at radius \(t\), minus the stock slope, equals

\[
\frac{\frac{1}{1+qu}+\frac{1}{1+q/u}}2-\frac1{1+q}
 = \frac{q(q-1)(u-1)^2}{2(1+q)(1+qu)(u+q)}.
\]

For every positive radius the denominator is positive. A negative stock margin, or binary stock gold probability below one half, gives a strictly positive finite odd response **smaller** than \(s f'(m)\). At zero stock margin the odd response equals \(s/2\) exactly. At positive stock margin the finite odd response **exceeds** its tangent. Lean checks all three cases for every real margin and positive finite radius. The gold logit can be affine with the rival fixed, so the finite odd remainder can arise exclusively from vocabulary normalization. One worked case with \(m=-\log4\) and \(s=\log16\) gives \(O=\tfrac12\log52\approx1.9756\) versus \(s f'(m)=\tfrac45\log16\approx2.2181\).

A further exact bound holds at every stock margin: \(O_{\rm binary}(m,s)>s f'(m)/2\) for \(s>0\). For \(m<0\) the stronger bound \(O_{\rm binary}>s/2\) follows by comparing the exponential of twice the odd response to \(e^s\). After multiplying by the positive denominator, that inequality reduces to \((e^{-m}-1)(e^s-1)>0\). For zero or positive margins, the exact or expanding cases imply the half-tangent bound. Any nonnegative weighted mean of such token effects retains the half bound when all affine signed margin steps are nonnegative and at least one active weighted step is positive. Mixed signs, off-center issued pairs and nonlinear effective margins call for an explicit replay rather than the aggregate bound.

The multiclass log probability has the same binary formula after replacing the rival logit by the log-sum-exp over all alternatives. The margin must then be checked for affinity along the path. Separate sign changes, heterogeneous stock probabilities and non-affine logit movement can combine in the measured token mean.

## Implication for the numerical diagnostic

First verify that the near-zero normalized odd secants on the exact same two stock-anchored FP32 paths approach the represented VJP. Preserve the two originally issued words at \(t=1\); re-quantizing smaller FP32 steps would test a different numerical map. Report each sign separately and the signed contributions of gold logit and vocabulary normalizer. If desired, compare the actual response to exact normalization of locally affine logits. Matching the small-step score secant checks the tangent implementation. The measured logit and normalizer remainders at larger steps can then localize compression. The binary theorem establishes a possible mechanism and its sharp sign conditions under the stated model. Assigning the empirical oracle gap to that mechanism requires the measured decomposition.

## Reproduction

Lean 4.23.0 checked all 15 statements with warnings as errors. The exact cached-Mathlib axiom audit lists `propext`, `Classical.choice`, and `Quot.sound`. [Audit](lean-axioms.txt)

```sh
sh check.sh /path/to/cached/mathlib /path/to/lean-4.23.0/bin/lean
```
