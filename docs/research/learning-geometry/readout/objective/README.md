# Can two teaching signals come from one loss?

Suppose the first parameter block $x$ follows a loss $A$ and the second block $y$ follows a different loss $B$. At each step both gradients are computed at the same model. Is the result equivalent to taking the gradient of a single loss?

## A rectangle is a test

Hold one block fixed while changing the other. An exact common objective must agree with $A$ on the first kind of difference and $B$ on the second kind. Compute the change around a rectangle in parameter space. Returning to the starting point must give zero. This requires

$$
A(x,y)-A(x_0,y)-A(x,y_0)+A(x_0,y_0)
=B(x,y)-B(x_0,y)-B(x,y_0)+B(x_0,y_0).
$$

The condition on all such rectangles at a fixed base point is also sufficient. One possible objective is

$$L(x,y)=A(x,y)-A(x_0,y)+B(x_0,y).$$

It is unique up to a constant. For scalar coordinates on the real line, matching the partial derivatives of differentiable slices implies matching all their finite differences. The proof applies the fact that a differentiable function with zero derivative is constant to each difference of slices.

## A reader with one hidden value and one output weight

Let $p=1/(1+\exp(-xy))$ predict the probability of the observed token in a binary vocabulary. Suppose the reader has weight $1-a$ and memory contributes probability mass $c$ for that token. For a probability mixture take $0\leq c\leq a<1$. The two losses are

$$N=-\log p,\qquad M=-\log((1-a)p+c).$$

On the unit square, three corners have $p=1/2$. At $(1,1)$ it is larger. If memory gives the token any positive mass, $M-N=\log[p/((1-a)p+c)]$ increases strictly between those probabilities. The two rectangles disagree. **Neither assignment of these two gradients to the two blocks can come from a single differentiable scalar objective in this example.**

If the bank misses, $c=0$. Then $M=N-\log(1-a)$ and ordinary loss matches both sets of changes. No memory is the special case $a=c=0$.

This counterexample concerns the gradient before any optimizer. It does not assert that every network or sum over examples violates the rectangle test. It does not imply cycling, divergence, better or worse prediction, or any particular AdamW trajectory. The training intervention tests prediction separately.

## Reproduce

With Lean 4.23.0 and the Mathlib v4.23.0 build on LEAN_PATH, run `bash proof.sh`. The script checks [the source](Credit.lean) and audits all 12 statements with warnings treated as errors. [Compiler and axiom output](audit.log)
