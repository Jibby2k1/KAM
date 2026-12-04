# Why the fitted SiLU mixed contrast stays positive

The fitted SiLU head compresses the two-factor interaction. At update 256 on the registered fitting inputs, **36.75%** of the individual unit-corner activations lie in negative local curvature. All measured finite unit contrasts still have positive curvature when averaged over their two factor ranges. The mean normalized contrast falls from **0.879** at initialization to **0.557** at update 256. Applying the quadratic even map to the same final SiLU weights gives head contrast RMS **18.82**, versus **6.90** with SiLU. These are geometry measurements. The separate registered learning comparison is the source for accuracy and learning speed. [Checkpoint and probe receipt](shift-curvature.safe.json) · [Registered learning comparison](README.md)

![Single-unit SiLU sign boundary and the learned contrast relative to a quadratic](../../../docs/demo/media/query-shift-curvature.png)

[Vector figure](../../../docs/demo/media/query-shift-curvature.pdf)

## Four corners measure average curvature

For one hidden unit, let \(z\) be the common nuisance projection, and let \(p\) and \(q\) be its signed projections of the two factor amplitudes. Its preactivation is \(z+s p+t q\) with \(s,t\in\{-1,1\}\). Twice SiLU has a linear odd part and the even part \(g(a)=a\tanh(a/2)\). The odd part cancels exactly on all four corners. The centered mixed contrast of this unit is

\[
C(z,p,q)=\frac{g(z+p+q)-g(z+p-q)-g(z-p+q)+g(z-p-q)}4
       =pq\;\mathbb E[g''(z+pU+qV)],
\]

where \(U,V\) are independent uniforms on \([-1,1]\). The equality follows from applying the fundamental theorem of calculus to each coordinate in succession. It also holds for negative \(p\) or \(q\), since the right side uses the signed outer product of the two factors. If either factor is zero, \(C=0\). The matched quadratic even map has \(g''=1\), so its contrast equals \(pq\) for every nuisance shift.

For SiLU,

\[
g''(a)=\operatorname{sech}^2(a/2)\,[1-(a/2)\tanh(a/2)].
\]

Let \(s_*\) be the unique positive solution of \(s\tanh s=1\), and put \(a_*=2s_*\approx2.3993572805\). The pointwise second derivative is positive inside \((-a_*,a_*)\), zero at the endpoints and negative outside. The finite average is positive when \(|z|+|p|+|q|\le a_*\) and negative when \(|z|-|p|-|q|\ge a_*\), provided both factors are nonzero. These two bounds are sufficient. For intermediate shifts the full average determines the sign. Since \(g''\le1\), the SiLU contrast after normalization by \(pq\) is bounded above by the quadratic reference. [Numeric integral checks](diagnose_shift_curvature.py)

## The finite contrast changes sign exactly once with absolute shift

Fix \(P=\max(|p|,|q|)\) and \(Q=\min(|p|,|q|)>0\). The first uniform average is

\[
h_P(x)=\frac{g'(x+P)-g'(x-P)}{2P}.
\]

This function is even. For \(0\le x\le P\), its arguments bracket zero and \(h_P(x)>0\) because \(g'\) is odd and positive for positive arguments. For \(x>P\), both arguments are positive. When they both lie below \(a_*\), \(g'\) is increasing and their difference is positive. When both lie above \(a_*\), \(g'\) is decreasing and their difference is negative. In the intervening band, the first term decreases and the second increases, so the difference strictly decreases. Continuity gives a unique positive zero \(r_P\in(P,P+a_*)\).

The full normalized contrast is the average of \(h_P\) over \([z-Q,z+Q]\). For \(0\le z\le r_P-Q\) this interval has positive average. For \(z\ge r_P+Q\) it has negative average. Throughout the open intervening band, \(z-Q>-r_P\) because \(Q\le P<r_P\). Hence \(h_P(z-Q)>0>h_P(z+Q)\), which gives a strictly negative derivative of the sliding average. There is one threshold \(b_{P,Q}\in(r_P-Q,r_P+Q)\). For \(|z|<b_{P,Q}\) the normalized contrast is positive, it is zero at equality, and it is negative for larger absolute shifts. The threshold is the unique positive solution of the four-corner equality itself. In particular, even very large factor offsets have positive finite normalized contrast at zero shift.

Lean independently checks the zero-shift guarantee for the actual real SiLU even function. The proof shows strict increase with absolute input and compares $|p+q|$ with $|p-q|$. It proves $C(0,p,q)/(pq)>0$ for any nonzero product. The threshold for nonzero shifts follows from the calculus argument above. [Lean proof](ShiftCurvature.lean) · [Compiler audit](shift-lean-audit.txt)

## Inside a unit and across the head

The sum of two independent uniform offsets has a trapezoidal density. Its support is \([-P-Q,P+Q]\). The density is constant at \(1/(2P)\) on \([-P+Q,P-Q]\) and linear on the two outer intervals. On a density piece \(mx+c\), the primitive for integrating its product with \(g''(z+x)\) is \((mx+c)g'(z+x)-m g(z+x)\). Clipping each piece to \([-a_*-z,a_*-z]\) gives the positive local-curvature area. Subtracting the signed full average yields the magnitude of the negative area. At update 256 on fitting probes, the mean positive area is **0.56376** and the mean negative magnitude is **0.00637**, giving **0.55738**. The negative area explains about **1.4%** of the gap from the quadratic reference of one.

The residual head sums unit contrasts with the trained output weights \(\beta_j\). Its contrast is \(C_{\mathrm{head}}=\sum_j \beta_j C_j\). Even when every normalized unit contrast is positive, the signed factors and output weights can cause unit contributions to oppose one another. Across the fitting probes, the ratio of summed absolute head contrast to summed absolute individual contributions is **99.51%** at update 256. Every fitted-probe head contrast is positive from the first update onward. Positive mixed contrast is only one property of a quartet. Main effects and offsets still affect whether all four rankings are correct.

| Update-256 probe | Negative-curvature unit corners | Negative finite unit contrasts | Negative finite units' share of absolute head contributions | Mean normalized unit contrast |
|---|---:|---:|---:|---:|
| Original fitting inputs, nuisance 0.42 | 36.75% | 0.00% | 0.000% | 0.557 |
| Fresh amplitudes, zero nuisance | 40.10% | 0.00% | 0.000% | 0.490 |
| Fresh amplitudes, nuisance 0.42 | 40.41% | 0.00% | 0.000% | 0.480 |
| Fresh amplitudes, nuisance 0.84 | 42.11% | 0.04% | <0.001% | 0.455 |
| Fresh amplitudes, nuisance 1.68 | 46.87% | 1.46% | 0.031% | 0.392 |

All head contrasts at update 256 stay positive in these fresh probes. The nuisance strengths are standard deviations of the original generated nuisance coordinates. Fresh probes use six ordered pairs of unseen amplitudes, 24 independent generated groups per pair and seed, and the same random directions across the four nuisance strengths. Means average the six fit seeds. These fixed-weight, post-hoc probes supply no new accuracy estimate and did not select a model or checkpoint. The observed compression makes a curvature-preserving matched training intervention a testable explanation of the registered acquisition gap. [All 14 ages, settings and seed ranges](shift-curvature.safe.json)

## Replay

Authenticate the pinned public receipt and original generator, then verify all 168 stored colocated nonlinear checkpoints against the archive. Use the checkpoints produced by the original run. The diagnosed fit contrast reproduces the archived mixed-contrast RMS at every selected age to within \(3.56\times10^{-15}\). Gauss–Legendre quadrature independently checks the double-integral formula and the clipped density primitive. Both checkpoint directories from the original repeat produce the same diagnostic bytes.

```sh
python3.11 -B diagnose_shift_curvature.py --archived results.safe.json \
  --checkpoints "$ORIGINAL_CHECKPOINTS" --output "$FRESH_RECEIPT"
cmp shift-curvature.safe.json "$FRESH_RECEIPT"
python3.11 -B plot_shift_curvature.py --receipt shift-curvature.safe.json
```
