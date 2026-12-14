# When does a training constraint transfer to another batch?

The decoder makes two decisions. Is the next piece new to this prefix? Which piece is it inside that group? The overall log loss is the sum of the two losses. We might try to protect the first decision while letting the second improve. Two things can go wrong. The examples may disagree on which parameter changes protect the first decision. The direction we remove may also carry useful information for the second.

![A two-coordinate example. Removing the horizontal component of the full displacement preserves the training group loss to first order but halves the held total gain.](projection.png)

This is a worked example in exact arithmetic. Every quantity in the diagram is a first-order prediction from specified gradients.

## A minimum-change update

Use the decoder after a detached training step as the origin. Let $d$ be the displacement from that origin to the decoder trained with the helper. Evaluate all gradients at the origin. Let $g$ denote the gradient of average new-versus-seen log loss on the training batch. Use raw decoder scores throughout.

For nonzero $g$, set

$$a=\frac{g\cdot d}{g\cdot g},\qquad P d=d-a g.$$

Since $g\cdot P d=0$, the training batch's average binary loss stays fixed to first order. This protects one average. Individual tokens may still change. Any other choice $x$ with $g\cdot x=0$ satisfies

$$\|d-x\|^2=a^2\|g\|^2+\|P d-x\|^2.$$

Thus $P d$ is the unique closest allowed displacement in Euclidean parameter coordinates. This statement depends on the coordinates used. If $g=0$, every displacement is allowed and the closest is $d$.

## Exact limit on another batch

Let $h$ be the held batch's binary gradient. Decompose $h$ along the same training direction. Its parallel component vanishes when dotted with the projected displacement. Hence

$$|h\cdot P d|=|(P h)\cdot P d|\leq \|P h\|\,\|P d\|.$$

The bound is sharp. Taking $d=h$ gives equality. For nonzero $g$, the first-order held binary change vanishes **for every displacement** exactly when $h$ is a scalar multiple of $g$, including zero. To see necessity, choose $d=h$. Then $0=h\cdot P h=\|P h\|^2$. A particular displacement may still transfer perfectly when the two gradients disagree.

## What actually improves total loss?

Let $c$ be the held gradient of the within-group loss. Write $S_k(v)=-k\cdot v$ for the predicted loss saved against the detached baseline. Projecting changes total predicted saving by

$$S_{h+c}(P d)-S_{h+c}(d)=a(h\cdot g)+a(c\cdot g).$$

The terms separate the improvement on group membership from its effect on token identity. For a length-matched control $s d$ with $s=\|P d\|/\|d\|$ when $d\ne 0$, add $(1-s)S_{h+c}(d)$ to the right side. This distinguishes the change in direction from simply shrinking a step.

In the diagram, $g=(1,0)$, $d=(1,1)$, $h=(1,1)$ and $c=(-2,-2)$. Projection gives $(0,1)$. The training binary derivative falls from one to zero. The held binary derivative only falls from two to one. The held within-group saving falls from four to two. Overall predicted saving falls from two to one. This example can be realized locally by binary logistic losses with wrong-class logits $2g\cdot x$, $2h\cdot x$ and $2c\cdot x$ at $x=0$. Each loss is $\log(1+\exp(z))$, whose derivative with respect to $z$ is $1/2$ there. This realization illustrates the gradients and is outside the Lean proof.

## From derivatives to observations

If the stored displacement is $v$, its training binary derivative is exactly $g\cdot(v-P d)$. Finite movement adds curvature error. Suppose measured total savings for the projected and full branches differ from their predictions by at most $e$ and $r$ respectively, including rounding. A projected prediction above $e$ and a projected advantage above $e+r$ guarantee a realized win over both detached and full. This is conditional on the error bounds. It supplies no prior estimate of those bounds, no assurance against a shuffled control, and no claim about subsequent updates.

## Verification

[Project.lean](Project.lean) contains 20 checked statements, including elementary dot-product identities. The [axiom log](Project.log) uses only the standard three axioms. Run `sh verify.sh` with Lean and Mathlib 4.23.0 available through the environment. Run `python plot.py` with Matplotlib to regenerate the diagram.

| Result | Lean declarations |
| --- | --- |
| Closest displacement and norm decomposition | `trainZero`, `energy`, `closest`, `uniqueNearest`, `zeroTraining` |
| Transfer criterion and sharp squared bound | `transfer`, `universal`, `leakageBound`, `sharp` |
| Savings, rescaling and explicit example | `gainChange`, `net`, `sameLength`, `reversal` |
| Conditional finite-change guarantee and rounding identity | `heldCert`, `rounded` |
