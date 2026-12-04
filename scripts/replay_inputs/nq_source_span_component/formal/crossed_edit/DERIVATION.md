# How much crossed-edit interaction comes from rounding?

Crossed source edits give four represented residual vectors $x_{00},x_{10},x_{01},x_{11}$ at a fixed host and bank. Let $a=x_{10}-x_{00}$ be the first edit and $b=x_{01}-x_{00}$ the second. In exact arithmetic these define a parallelogram whose fourth corner is $p=x_{00}+a+b$. The actual fourth vector can depart from $p$ after the native BF16 add. Call its displacement $e=x_{11}-p$. Work in exact reals on the stored coordinates when computing this defect.

For a scalar downstream readout $f$, insert the exact corner $p$ into the signed contrast.

$$
\begin{aligned}
I
   &= f(x_{11})-f(x_{10})-f(x_{01})+f(x_{00})\\
   &= \underbrace{f(x_{11})-f(p)}_{\text{defect contribution}}
      +\underbrace{[f(p)-f(x_{10})]-[f(x_{01})-f(x_{00})]}_{\text{exact-parallelogram interaction}}.
\end{aligned}
$$

The last term asks whether adding $b$ changes the score by the same amount before and after adding $a$. If an independently justified sensitivity $L$ bounds the first contribution by $L\lVert e\rVert$ and a bound $M\lVert a\rVert\lVert b\rVert$ holds for the change in the $b$-increment, the triangle inequality gives

$$
|I| \le L\lVert e\rVert + M\lVert a\rVert\lVert b\rVert.
$$

The exact interaction has absolute size at least $|I|-L\lVert e\rVert$. This can certify a downstream interaction if the measured effect exceeds the independently justified allowance. With $e=0$, the two interactions agree exactly. If both pairs connected by one edit have identical inputs, every readout gives zero contrast.

## Worked examples

An affine readout $f(x)=g(x)+c$ has $I=g(e)$ exactly. Its entire contrast comes from the fourth-corner displacement. For $f(t)=t^2$ at $0,1,2,4$, the exact corner is $3$, the closing term is $16-9=7$, and the exact interaction is $9-1-4=4$. Both terms point in the same direction, so the observed contrast is $11$. On an exact scalar rectangle the same quadratic gives $2ab$.

In the native source-span study the scalar is teacher-forced answer log likelihood. Its downstream network and probability normalization can both contribute to the exact-parallelogram interaction. A small BF16 displacement alone supplies no sensitivity bound. The theorem applies to a fixed host and readout. [Registered source-state intervention](../../PROSPECT.md)

Lean 4.23.0 with Mathlib v4.23.0 verifies ten declarations with warnings treated as errors. The checked examples attain both bounds. The audit names only the standard `propext`, `Classical.choice` and `Quot.sound` dependencies. Replay with `sh check.sh /path/to/built/mathlib /absolute/path/to/lean`. [Lean source](CrossedEditInteraction.lean) · [Axiom audit](lean-axioms.txt)
