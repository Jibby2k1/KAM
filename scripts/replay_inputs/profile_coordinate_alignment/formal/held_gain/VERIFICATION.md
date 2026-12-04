# Held alignment error and the signed cross-trace

For a fixed group of held profiles, write \(z_i=x_i-\mu_X\) and \(t_i=y_i-\mu_Y\). The identity and orthogonal predictions use the same fitted means and scale \(s>0\), with centered predictions \(sz_i\) and \(sQz_i\). Their squared norms match. Expanding the squared errors leaves only the cross terms:
\[
 G=\mathrm{SSE}(I)-\mathrm{SSE}(Q)
   =2s\sum_i\big(\langle t_i,Qz_i\rangle-\langle t_i,z_i\rangle\big).
\]
For row vectors \(Z,T\) and row action \(ZQ\), the bilinear sum is \(\operatorname{tr}(Q^{\mathsf T}Z^{\mathsf T}T)\). Lean verifies the coordinate expansion as well as the isometric identity. The change has the sign of the paired held cross-trace change when \(s>0\). It can be negative even when the training trace increased and held pairwise strain is zero.

For any candidate prediction, put \(r_i=y_i-\widehat y_{I,i}\), \(d_i=\widehat y_{Q,i}-\widehat y_{I,i}\), \(R=\sum_i\langle r_i,d_i\rangle\), \(D=\sum_i\|d_i\|^2\), and \(E=\sum_i\|r_i\|^2\). The same gain is exactly \(G=2R-D\). The old and new held errors also imply \(G\le 2E-D/2\) by expanding \(\|r_i+(r_i-d_i)\|^2\ge0\). Thus a move with \(D\ge4E\) cannot help. The inequality is sharp at \(r_i=d_i/2\). An externally justified identity error bound \(E\le\sigma^2\) gives the outcome-free sufficient screen \(D\ge4\sigma^2\). The sufficient screen requires a bound on identity-error energy. Pair-distance residuals measure a separate quantity.

For a frozen chord scaled by \(\alpha\), the gain is \(2\alpha R-\alpha^2 D\). If \(R\le0\), every positive step on that chord is nonbeneficial. If \(0<R<D/2\), the full correction hurts while a smaller positive step can improve the retrospective held error. The sign of the realized full gain alone leaves those two mechanisms unresolved. A future non-training prediction could use a separately qualified identity-residual bound to screen excessive movement. Any fitted damping factor would require separate calibration. In the exact symmetric-noise control, pairing \(r\) and \(-r\) at the same predictions gives mean gain \(-D\). Extending this statement to a random held population requires the corresponding conditional residual mean assumption.

The invented scalar reflection fixture uses training inputs \((1/4,3/4)\) and later values \((3/4,1/4)\). It solves the training pairing exactly. On held inputs at the same two earlier coordinates, later values are \((3/8,7/8)\), so the held pair distance stays \(1/2\). Identity held SSE is \(1/32\) and reflection held SSE is \(17/32\). These theorems concern finite fixed profiles in exact real arithmetic. Any claim about a trained model's downstream answers or numerical isometry error requires separate measurement.

## Replay

Run `sh check.sh /path/to/built/mathlib /absolute/path/to/lean`. Lean 4.23.0 compiles with warnings treated as errors and verifies the exact axiom audit. The source uses generated arithmetic examples only.
