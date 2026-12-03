# When a changed prediction improves log loss

Let \(p\) be a strictly positive probability vector on a finite vocabulary. A realized logit edit \(d\) changes it to \(p_d(i)=p(i)e^{d_i}/Z\), where \(Z=\sum_i p(i)e^{d_i}\).

For an observed target \(y\), the gain in negative log likelihood is
\[
\log \frac{p_d(y)}{p(y)}
=d_y-\mathbb E_p d-D_{\mathrm{KL}}(p\|p_d).
\]
Indeed, \(\log(p_d(i)/p(i))=d_i-\log Z\). Averaging the opposite sign under \(p\) gives \(D_{\mathrm{KL}}(p\|p_d)=\log Z-\mathbb E_p d\). This is the part of the gain independent of the realized target for a fixed edit. The affine correction \(d_y-\mathbb E_p d\) carries the label dependence.

For conditional target probabilities \(\pi\), positive expected gain holds exactly when \(\mathbb E_\pi d-\mathbb E_p d>D_{\mathrm{KL}}(p\|p_d)\). If \(\pi=p\), every finite edit has nonpositive expected gain. A common shift in all output logits changes neither the probabilities nor the gain. These apply to the realized terminal vector even if upstream computation has branching or nonlinearity. A single observed target contributes one sample of conditional correction.

For example, set \(p=(1/2,1/2)\) and \(d=(\log 2,0)\). The edit yields \(p_d=(2/3,1/3)\). If the first target occurs, the gain is \(\log(4/3)\). Its correction is \(\tfrac12\log 2\) and its cost is \(\log(3/(2\sqrt2))\). If the true outcome probabilities remain equal, the average gain is the negative of that same cost.

The [prospective E727 analysis](PROSPECTIVE_E727.md) applies the identity to the two original fixed-score selections while preserving the parent's held decision. The generated smoke uses an independent positive and negative label-tilt oracle, exact stock and common-shift controls, and checks all original paired intervals independently. The Lean replay checks 14 statements with warnings treated as errors and standard axioms only. Run [check.sh](check.sh) with a built Mathlib v4.23.0 checkout, the Lean 4.23.0 executable and Python 3.11+ with NumPy.
