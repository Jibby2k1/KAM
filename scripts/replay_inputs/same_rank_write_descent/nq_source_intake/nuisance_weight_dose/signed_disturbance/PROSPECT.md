# Diagnose finite removed-witness disturbance by edit sign

The fixed-dose test measures the response to two exact BF16 weight edits, plus and minus. On the witness-removed input, subtract the same stock answer loss from each of the two edited losses and call the differences \(p,m\). Define the sign-even response \(e=(p+m)/2\) and the sign-odd response \(o=(p-m)/2\). The registered average absolute disturbance satisfies
\[
D=\frac{|p|+|m|}{2}=\max(|o|,|e|)
=|o|+\max(0,|e|-|o|).
\]
When the two losses move in the same direction, the even channel dominates. When they move in opposite directions, the odd channel dominates. Equal magnitudes allow a tie. This identity applies separately to each held article and archived fit. The mean of the maxima is computed before pooling.

The odd response can contain higher-order effects. The even response can reflect deviations from equal and opposite represented weights and finite nonlinearity. For diagnostic attribution, let \(\delta_\pm\) be the actual issued matrix minus the same represented stock weight and let \(g\) be the local stock covector from the frozen reader. The predicted response is \(l_\pm=\langle g,\delta_\pm\rangle\). Its even term is \(\langle g,(\delta_++\delta_-)/2\rangle\). Observed response minus predicted response is a finite nonlinearity and numerical remainder for that local approximation. Because autograd treats the BF16 casts through their supplied derivatives, this is a diagnostic linearization at represented inputs. The two observed loss differences still come from the exact native BF16 forward.

The first-order disturbance approximation \(\widehat D=(|l_+|+|l_-|)/2\) differs from \(D\) by at most the mean absolute two-sign remainder. A protected step whose predicted advantage against its matched sham exceeds their combined remainder retains that ordering on the exact measured losses. The Lean audit checks this bound, the pointwise decomposition and the comparison certificate.

## Measurement sequence

After independent scoring and grading accept the fixed-dose run, compute the two disturbance contributions on the same complete sealed role using only the validated scalar tapes. The reducer retains the original article and seed pairing, both directions and all six fits. Confirm the additive identity for each case. Report the three direction means per route and paired protected-minus-sham changes in odd magnitude, excess even response and total disturbance. Whole-article intervals preserve both width strata and six fits. These are descriptive mechanism measurements on the same role. Use this descriptive analysis after the registered route decisions have been recorded.

Advance to stock covector capture only if the decomposition leaves a material ambiguity. Reuse the earlier exact native covector code at the original route's stock function and the already sealed represented edits. In the held removed-view forward, verify exact stock NLL and compute separate FP64 inner products for the two matrices. Pool absolute predictors and remainders by article and width. A protected first-order disturbance advantage with large finite remainder motivates a smaller verified curvature scale or a distribution-level objective on a separate development role. Little first-order advantage motivates checking whether the basis nuisance span transfers to new covectors. The same measured direction is retained through this diagnosis.
