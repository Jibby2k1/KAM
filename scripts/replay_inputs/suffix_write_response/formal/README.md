# E707 What symmetric suffix writes identify

For a fixed recipient \(x\), direction \(u\) and scalar margin \(F\), define
\[
O_x(u)=\frac{F(x+u)-F(x-u)}2,\qquad
B_x(u)=\frac{F(x+u)+F(x-u)}2-F(x).
\]
The two endpoint changes are \(O_x(u)+B_x(u)\) and \(-O_x(u)+B_x(u)\). A fixed answer and fixed rival supply one margin throughout the segment. A margin that switches its rival can lose differentiability.

If the derivative varies along the segment by at most \(L|t|\|u\|\) in operator norm, Lean checks
\[
|O_x(u)-DF(x)u|\le L\|u\|^2/2,\qquad
|B_x(u)|\le L\|u\|^2/2.
\]
The proof integrates the one-sided derivative envelopes. A separate theorem gives \(M/6\) odd error along the scalar segment when the sum of the opposite derivatives, minus twice the midpoint derivative, is bounded by \(M t^2\) at scalar dose \(t\). The sharper bound uses this additional symmetric remainder premise.

For represented signed offsets \(p,n\), set \(m=(p+n)/2\) and \(d=(p-n)/2\). The observed odd response is exactly \(O_{x+m}(d)\). The bend around stock equals \(B_{x+m}(d)+F(x+m)-F(x)\). A bound against the nominal slope \(DF(x)u\) can include
\[
L\|d\|^2/2+L\|m\|\,\|d\|+\|DF(x)\|\,\|d-u\|.
\]
This separates variation along the actual pair, displacement of the effective center and error in the represented probe direction.

## Dose-matched probes

Write \(DF(x)u=\langle g,u\rangle\) and use a fixed orthonormal family \(e_i\) of size \(r\). At positive dose \(\delta\), synthesize an estimated gradient using coefficients \(O_x(\delta e_i)/\delta\). Its distance from the span projection \(P g\) is at most \(\sqrt r\,L\delta/2\) under the registered per-probe segment bound. The norm of \(P g\) is the largest absolute derivative attainable by a unit-ball direction in that span. The full gradient norm can exceed this projected norm. A weak finite response on every basis axis also leaves nonlinear combinations unidentified.

## Exact examples

At zero query, take two fixed scalar keys \(0,1\) and fixed values \((1,0),(0,0)\). Uniform dot weights write \((1/2,0)\). A genuine radial penalty of \(-\log 2\) on the second key writes \((2/3,0)\), so the displacement has norm \(1/6\). With suffix margin
\[
F(v_1,v_2)=(v_1-1/2)/64+v_2+(v_1-1/2)^2,
\]
the radial displacement has odd response \(1/384\) and bend \(1/36\). The equal-norm direction \((0,1/6)\) gives odd response \(1/6\) and zero bend.

Both \(F(x,y)=xy\) and \(F(x,y)=x^2y\) have zero derivative at the origin and give exactly zero odd and bend on each axis of the complete orthonormal plane basis, at every dose. At the same norm as the axial writes \((5,0)\) and \((0,5)\), the off-axis write \((3,4)\) gives bend \(12\) in the first example and odd response \(36\) in the second. A separate linear example gives zero projected norm on one axis while the full gradient norm is one.

The finite identities concern writes into one fixed suffix recipient and its chosen scalar margin. They support comparisons of downstream response directions under matched geometry. Model competence, represented-state parity, the distribution of learned directions, and the relation of the margin to unrestricted prediction require separate evidence.

## Replay

Run with Lean v4.23.0, a built Mathlib v4.23.0 checkout and Python 3.11 or later.

    ./check.sh /absolute/mathlib /absolute/lean /absolute/python3.11

The replay checks 26 public Lean theorems and the independent rational fixture. The fixture includes 384 scalar rays, 256 asymmetric represented pairs, 224 projection checks and two tight regularity-envelope controls.
