# Finite score budgets for fixed-key write recovery

Three trained KAM first-block heads can often reproduce the native radial write with an effective dot query. This audit asks how far those queries must move in score space. The unit is the range of logit changes across the fixed, unmasked keys, measured relative to the registered forward-KL query anchor. A common logit shift leaves this range invariant. The value write and its tolerance are those of the archived direct-fit assessment.

## Certificate

For fixed anchor logits \(s_i\), suppose an edited dot query has logit change \(\delta\) with \(\max_i\delta_i-\min_i\delta_i\le \rho\). After subtracting its minimum, the unnormalized weights are proportional to \(e^{s_i}r_i\) with \(1\le r_i\le e^\rho\). Freeze a direction \(a\) from the native-minus-anchor write and use \(y_i=a^\mathsf T v_i\). Matching the target to full-coordinate tolerance \(\epsilon\) requires a scalar expectation of at least \(t=a^\mathsf T U_{\rm native}-\|a\|_1\epsilon\).

A positive denominator reduces the comparison to a numerator. Its maximum over the relaxed box uses the largest multiplier on positive terms and the smallest on negative terms.

\[
 \sum_i e^{s_i+\rho}(y_i-t)_+ + \sum_i e^{s_i}\min(y_i-t,0).
\]

A strictly negative certified upper bound excludes every same-key dot query inside the budget. The relaxation includes all dot realizations and can also include logit shifts outside their score span. Its converse requires a realizable multiplier. Each constructive match was checked separately on its full write and its actual oscillation.

Lean verifies the signed corner maximum, the strict normalized threshold and zero boundary, and the conversion from coordinate-wise write tolerance to the scalar witness. A two-key example demonstrates sharpness under free logits and the additional restriction from identical keys. [Proof and exact controls](formal/README.md)

## Archived assessment

| Budget, nats | Excluded, all | Matched, all | Unresolved, all | Excluded, geometry-qualified | Matched, geometry-qualified |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.125 | 167 | 0 | 601 | 167 | 0 |
| 0.25 | 4 | 0 | 764 | 4 | 0 |
| 0.5 | 0 | 0 | 768 | 0 | 0 |
| 1 | 0 | 63 | 705 | 0 | 33 |
| 2 | 0 | 188 | 580 | 0 | 107 |
| 4 | 0 | 343 | 425 | 0 | 222 |

There were 768 complete views and 552 geometry-qualified views. At 0.125 nats, 65 of 384 paired model–family groups were excluded in both worlds. At 4 nats, 134 groups had a constructive match in both worlds. Direct fitting reaches 460 of 768 writes when no oscillation limit is imposed on the known candidate, including 315 of 552 geometry-qualified views. At 4 nats, 117 of those 460 constructions lie outside the budget. A different query could still match inside it. The archived carriers were reused, and the audit reads no labels or decoder predictions.

Joel RTX PRO 6000 job **53985144** completed. The public receipt pools sites and records the original aggregate SHA-256, registered protocol and physical stage. [Pooled counts](assessment.safe.json) · [Registered protocol](PROSPECTIVE_E721.md)
