# What a marker probe can establish

**Saving log loss over the true marker base rate gives a lower bound on marker information in the probe input.** It gives no guarantee of lower next-token loss.

Let Z range over finitely many groups with nonnegative weights summing to one. Let p(z) be the true probability of a binary marker B in group z and q(z) the probe probability, strictly between zero and one. Use natural logs and h for binary entropy. The marginal marker probability is E[p(Z)].

    h(E[p]) − E[cross(p,q)] ≤ h(E[p]) − E[h(p)] = I(B;Z)

The gap is the weighted mean of the Bernoulli KL divergences from p to q. Equality holds exactly when p and q agree in every positive-weight group. A negative probe gain gives no positive certificate. Different probes may differ in calibration or expressiveness, so an improved bound alone cannot prove increased information in the representation.

The result includes pure groups. At p = 0 the entropy is zero and the probe pays −log(1−q). At p = 1 the entropy is zero and the probe pays −log q. An interior probe therefore pays strictly positive excess on each such group with positive weight.

## Reading a training diagnostic

Use a single fixed probe and groups on which its prediction is constant. The finite-sample inequality holds exactly for the empirical weights and frequencies, including one-off states that identify individual examples. This can exaggerate apparent information. With a changing probe over training batches, the predictor may depend on the training step as well as the representation. Pooling those observations without accounting for the step does not certify a single frozen state.

A population statement requires expectations under the same population law. Independent evaluation of a frozen probe estimates them, with sampling uncertainty. Subtracting probe loss from the loss of an arbitrary fitted constant can overstate the bound if that constant misses the true marginal. Use the marginal entropy of the law being analyzed.

A marker determined by the available token history adds no new information to the full history. An intermediate representation can still discard that marker. For a concrete separation let the state encode a fair marker exactly and let the next token be an independent fair binary outcome. The marker carries log 2 nats in the state, while next-token information is zero. The deterministic and constant-conditional cases are both verified. The [training study](../PLAN.md) needs its separate next-token comparisons to establish predictive benefit.

[Lean proof](Marker.lean) · [Audit](audit.log). Run `lake env lean -DwarningAsError=true Marker.lean` with Mathlib v4.23.0. Lean 4.23.0 with warnings treated as errors verified eight declarations using only propext, Classical.choice and Quot.sound. The proof concerns finite laws. No training runs, empirical estimates or population confidence intervals were produced.
