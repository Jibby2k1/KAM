# A shrinking preference can look like learning

Take four edits with required signs $s=(+1,-1,-1,+1)$. Suppose a model always favors V over W by two logit units. It gets two signs right and fails the quartet. Halving every gap leaves those decisions unchanged, yet the auxiliary loss falls from **1.127 to 0.813 nats**. The interaction stays exactly zero.

Write $z_i$ for the V minus W logit gap and $D=(z_0-z_1-z_2+z_3)/4$. Factor $e^{-s_i z_i/2}$ out of $1+e^{-s_i z_i}$ to separate two ways the loss can fall.

$$
L=\tfrac14\sum_i\log(1+e^{-s_i z_i})
 =\tfrac14\sum_i h(z_i)-\tfrac12D,\qquad
h(z)=\log(e^{z/2}+e^{-z/2}).
$$

The first term penalizes large gaps regardless of sign. The second rewards the intended interaction. Each view has equal weight. The same algebra applies to the sham with its own four views.

There is also a quantitative check. Since $h(z)\ge\log 2$, we have $D\ge 2(\log 2-L)$. A loss below $\log 2$ guarantees positive interaction. The bound survives averaging over quartets evaluated at the same checkpoint. It gives no guarantee that all four signs are correct.

## What the gradient rewards

For any differentiable path of logit gaps, let a dot denote its derivative. Then

$$
\dot L=\tfrac14\sum_i
  \frac{e^{z_i/2}-e^{-z_i/2}}{2(e^{z_i/2}+e^{-z_i/2})}\dot z_i
  -\tfrac12\dot D .
$$

On the path $z_i(t)=t z_i$, the interaction is $tD$. If $D=0$ and at least one gap is nonzero, the derivative at $t=1$ is strictly positive. **Every uniform shrink by $0\le t<1$ strictly reduces the loss while preserving zero interaction.** Zero gaps uniquely minimize the loss at $\log 2$ under this constraint. At zero, every strict decision ties. The unconstrained gradient can still favor an interaction if the model can move in that direction.

[Lean proof](DirectSupervision.lean) · [Compiler and axiom audit](DirectSupervision.audit)

The proof concerns ideal real-valued softplus for one quartet. A zero average interaction across different quartets does not imply each quartet has zero interaction. The scale path is in logit space. The result does not certify that a given parameter update follows that path, that total language-model loss falls, or that any trained model used this mechanism.
