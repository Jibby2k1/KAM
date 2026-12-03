# A rare key can defeat stock-weighted score RMS

For a two-slot stock row \((p,1-p)\), a score edit \((u,v)\) has variance
\[
 p u^2+(1-p)v^2-[p u+(1-p)v]^2=p(1-p)(u-v)^2.
\]
The normalized row after an exponential score edit changes its log odds by exactly \(u-v\). For \(0<p<1\), the mean-zero scores
\[
 h_1=\sqrt{(1-p)/p},\qquad h_2=-\sqrt{p/(1-p)}
\]
have unit stock-weighted RMS. Their difference is \(1/\sqrt{p(1-p)}\). Scaling this score direction by \(\beta\) gives RMS \(|\beta|\) and changes the log odds by \(\beta/\sqrt{p(1-p)}\).

## Two exact finite constructions

Set \(p=1/(1+x^2)\) and \((h_1,h_2)=(x,-1/x)\) for \(x>0\). At any fixed positive dose \(\beta\), the new rare mass is
\[
 q_+(x)=\frac{1}{1+x^2 e^{-\beta(x+1/x)}}.
\]
Lean checks the explicit deficit bound \(1-q_+(x)\le6/(\beta^3x)\). The stock rare mass approaches zero, and the new rare mass approaches one. The proof uses the cubic term of the positive exponential series.

The effect persists with a shrinking RMS. Take \(p=1/(1+x^4)\), use the mean-zero unit direction \((x^2,-1/x^2)\) and set \(\beta=1/x\). The actual score edits are \((x,-1/x^3)\). Lean checks \(1-q_+(x)\le120/x\) using the fifth term of the exponential series. The opposite edit gives \(0\le q_-(x)\le p\). The finite odd response \((q_+-q_-)/2\) and the finite even response \((q_++q_-)/2-p\) both approach \(1/2\), with explicit finite error bounds. The existential theorem gives an interior stock row and a centered edit of RMS below any positive budget whose rare mass increases by more than \(1-\varepsilon\), for every \(\varepsilon>0\). On two slots this increase is also the total variation displacement.

These limits range over changing stock rows. If \(p(1-p)\) is uniformly bounded below, the same variance identity bounds the squared score gap by the squared RMS budget divided by the mass-product floor. The exact constructions concern free two-slot score edits and do not assert that any fixed checkpoint can issue the required scores.

## Replay

Use Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.9 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3
```

Replay checks the source manifest and Mathlib revision, rebuilds with warnings as errors, and audits all 20 named public theorems for standard axioms.
