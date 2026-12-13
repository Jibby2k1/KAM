# When does a change along a key turn the gradient?

For one nonzero key, let $u$ be its unit direction. At fixed incoming score derivatives, adding the key penalty changes the gradient only along $u$. Write the two candidate gradients as $x=v+au$ and $y=v+bu$ with the same perpendicular part $v$. Set $t=\|v\|^2$ and $d=\|x\|\|y\|$. The comparisons below concern the two candidates before any training intervention. They apply even at weights reached by reflection.

## Reversing a projection is sometimes a small change

Their dot product is $t+ab$. It turns negative exactly when $ab<0$ and $|ab|>t$. Take $a=1$ and $b=-1$. If $t=3$ the angle is 60°. With $t=1$ it is 90°. With $t=1/3$ it is 120°. The sign change alone cannot tell us whether the new direction opposes the old one.

For nonzero gradients, $d^2=(t+a^2)(t+b^2)=(t+ab)^2+t(a-b)^2$. An angle above 45° has either a negative cosine or twice the squared cosine below one. The theorem `turn45` reduces this test to $t+ab<0$ or $(t+ab)^2<t(a-b)^2$. This avoids computing an inverse cosine. It also explains how a large change of radial strength can cross 45° without a sign reversal.

## How much alignment does the sign change cost?

First replace the two radial projections by their absolute values. This preserves both lengths, and it raises the cosine by exactly the first term below. The remaining loss measures disagreement in how much each gradient leans along the key.

$$
1-\cos(x,y)=
\frac{|ab|-ab}{d}
+\frac{t(|a|-|b|)^2}{d(d+t+|ab|)}.
$$

The second term follows by multiplying $1-(t+|ab|)/d$ by $(d+t+|ab|)/(d+t+|ab|)$. Both terms are nonnegative. The first is zero unless the projections have opposite signs. The second is zero exactly when the tangent vanishes or the two absolute projections agree.

For $a=0$, $b=2$, $t=1$, the angle is approximately 63.4° and the full loss $1-1/\sqrt{5}$ comes from the second term. For $a=1$, $b=-1$, $t=1$, the full loss of one comes from the first. A large turn and the mechanism behind it are separate observations.

## Scope and verification

The normalized formulas require $d>0$. Exclude zero norms from angles and account for them separately if an aggregate uses a zero-cosine convention. Compute terms on each observation before averaging with identical weights. A between-run difference of the two nonnegative terms can have either sign. These identities do not establish what causes a change in held-out loss or how AdamW transforms it.

[TurnSign.lean](TurnSign.lean) verifies the finite-vector inner product and obtuse criterion, the exact decomposition and nonnegativity, the zero remainder criterion and the algebraic 45° test. The proof assumes real arithmetic and a common tangent. Floating point errors, autograd, the numerical examples and the trigonometric interpretation of the threshold lie outside its scope. For a matching Lean and Mathlib 4.23.0 environment, run `lake env lean -DwarningAsError=true TurnSign.lean` from the project with the file in its root. The [axiom audit](audit.log) reports only propext, Classical.choice and Quot.sound across all nine theorems.
