# A finite odd-response bound with a displaced midpoint

Let \(x\) be the stock vector at a frozen reader cut and \(x_\pm\) be the two represented endpoints, promoted exactly to real values. Set \(b=(x_++x_-)/2-x\) and \(o=(x_+-x_-)/2\), so \(x_\pm=x+b\pm o\) even when rounding displaces the midpoint. Let \(F\) be a continuously differentiable scalar score, let \(D\) be its derivative in the dual norm, and define the finite odd response and stock prediction as

\[
O=\tfrac12\big(F(x+b+o)-F(x+b-o)\big),\qquad P=D(x)[o].
\]

## A Lipschitz derivative separates two sources of slope error

Assume \(\|D(x+b)-D(x)\|\le L\|b\|\) and \(\|D(x+b+t o)-D(x+b)\|\le L|t|\,\|o\|\) for \(-1\le t\le 1\). For a Euclidean or Frobenius bank these conditions follow from an \(L\)-Lipschitz gradient on a region containing stock and the centered segment. They can also be supplied just for the pairs stated here. The fundamental theorem of calculus along the segment gives

\[
O-D(x+b)[o]
 = \tfrac12\int_{-1}^{1}\big(D(x+b+t o)-D(x+b)\big)[o]\,dt.
\]

Dual norm and \(\tfrac12\int_{-1}^1|t|\,dt=\tfrac12\) bound the right side by \(L\|o\|^2/2\). The change in slope from stock to midpoint is at most \(L\|b\|\|o\|\), so

\[
|O-P|\le L\|o\|\left(\|b\|+\frac{\|o\|}{2}\right).
\]

The half-constant in the quadratic term is sharp under these assumptions. At stock and midpoint zero, \(F(t)=(L/2)t|t|\) has Lipschitz derivative \(L|t|\) and reaches equality at endpoints \(\pm r\). For \(F(t)=L t^2/2\) with stock zero, the midpoint-shift term \(L|b o|\) is exact and the centered error is zero. These witnesses show sharpness of the separate constants and do not assert that their sum is jointly optimal for every pair of nonzero magnitudes.

## A Lipschitz second derivative gives a cubic centered error

If \(r=\|o\|>0\), define the arclength parameter \(f(s)=F(x+b+s\,o/r)\) for \(-r\le s\le r\). Assume \(f''\) exists, is continuous, and is \(M\)-Lipschitz there. By integrating the difference of the opposite second derivatives,

\[
\left|f'(s)+f'(-s)-2f'(0)\right|
 = \left|\int_0^s\big(f''(v)-f''(-v)\big)\,dv\right|
 \le \int_0^s2Mv\,dv=Ms^2.
\]

The odd error about the midpoint is one half of the integral of that symmetric derivative difference from 0 to \(r\). Thus

\[
|O-D(x+b)[o]|\le \frac{M\|o\|^3}{6},\qquad
|O-P|\le L\|b\|\|o\|+\frac{M\|o\|^3}{6}.
\]

A Lipschitz Hessian in operator norm is sufficient for the arclength hypothesis, but a bound along the selected line alone suffices. In the endpoint parameter \(t\in[-1,1]\), the corresponding Lipschitz constant for \(d^2F(x+b+to)/dt^2\) is \(K=M\|o\|^3\). The formula includes zero dose by continuity and identically coincident endpoints. The cubic \(f(s)=Ms^3/6\) attains the coefficient \(1/6\) on every centered interval. When \(b\ne0\), quadratic-sized stock-prediction error can persist even with a smooth cubic-centered remainder. A second-order midpoint drift is sufficient to retain a cubic guarantee about stock. With larger drift, a cubic guarantee needs a sharper bound on the directional midpoint slope change.

For example, take \(\|b\|=1/64\), \(\|o\|=1/8\), and hypothetical certified constants \(L=M=1\). The gradient-only error allowance is \(5/512\). The stronger bound gives \(1/512\) from midpoint drift plus \(1/3072\) from the centered response, for \(7/3072\) in total.

## What the certificate covers

Use the actual endpoint words to form \(b,o\). [Frozen-suffix prospect](../PROSPECT.md) The score in the derivative bound is a differentiable mathematical shadow on the entire segment. The theorem treats represented endpoints as its inputs. It makes no differentiability claim for the BF16 execution map. Certified endpoint errors for the numerical shadow average in absolute value under the odd contrast. A certified error in the stock covector adds its dual norm times \(\|o\|\). Native-minus-shadow odd discrepancy needs its own allowance before claiming a native sign certificate. If a stock prediction exceeds the total bound in magnitude, its sign transfers to the certified finite contrast. The witness-minus-editorial or X-minus-U contrast can propagate cellwise certificates with the absolute values of its fixed contrast weights. Agreement on finitely many canaries or at two doses measures those cases and does not supply a certified Lipschitz constant along unobserved points.

The existing E707 suffix proof gives the symmetric quadratic certificate and the cubic coefficient from a supplied bound on \(f'(s)+f'(-s)-2f'(0)\). The new Lean module supplies that envelope from the second derivative, checks the arclength rescaling, and accounts explicitly for a represented midpoint away from stock. The nearby weighted-midpoint result controls a cancellation in an average of end values, while the affine-write shadow trusts externally supplied Taylor remainders. [Existing suffix proof](../../suffix_write_response/formal/SuffixResponse.lean) · [Checked rules](RepresentedOddError.lean) · [Axiom audit](lean-axioms.txt)

Replay under Lean 4.23.0 and a built Mathlib v4.23.0 checkout at 37df177aaa770670452312393d4e84aaad56e7b6. The script checks the repository’s existing suffix proof against its recorded SHA before compiling it and this module. It then verifies the exact output of the five `#print axioms` commands.

~~~sh
sh scripts/replay_inputs/frozen_suffix_reader_metric/finite_error/check.sh /path/to/mathlib /path/to/lean
~~~
