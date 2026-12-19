# Four-point matching with fixed marginal weights

**The matching probability redistributes a fifth of the total squared weight.** The other four fifths stay on the diagonal. This fixes the row and column masses while allowing the two candidate assignments to trade weight.

## A positive definite kernel

Order the points as query $Q$, reference $R$, donor $A$ and donor $B$. For $0\le p\le1$, write $a=\sqrt{p}/2$ and $b=\sqrt{1-p}/2$. The two diagonal blocks are identities.

$$
K=\begin{pmatrix}
1&0&a&b\\
0&1&b&a\\
a&b&1&0\\
b&a&0&1
\end{pmatrix}.
$$

For $x=(x_Q,x_R,x_A,x_B)$ the quadratic form is

$$
\begin{aligned}
x^\top Kx
&=(1-a-b)\|x\|^2\\
&\quad+a[(x_Q+x_A)^2+(x_R+x_B)^2]\\
&\quad+b[(x_Q+x_B)^2+(x_R+x_A)^2].
\end{aligned}
$$

Since $a^2+b^2=1/4$, we have $(a+b)^2\le1/2$. The lower bound $(1-\sqrt{1/2})\|x\|^2$ is strictly positive for nonzero $x$. Equality in the bound occurs for $p=1/2$ and $x=(1,1,-1,-1)$.

## Which mass is fixed?

Squares below are entrywise. Both directions of every pair are included.

| Matrix of weights | Each row or column | Total | Diagonal total |
|---|---:|---:|---:|
| Squared entries of $K$ | $5/4$ | $5$ | $4$ |
| Squared entries of $K/4$ (unit trace before squaring) | $5/64$ | $5/16$ | $1/4$ |
| Joint weights $W_{ij}=K_{ij}^2/5$ | $1/4$ | $1$ | $4/5$ |

Dividing each squared row by its mass gives a matrix with all row and column sums one and each self-weight $4/5$.

## Where the matching enters

Take symmetric distances $d_{ij}$ with zero diagonal. Let $E_{ij}=\exp(-t d_{ij}^2)$, $t\ge0$. The ratio for $K$ or its unit-trace version is

$$
\begin{aligned}
S(p)&=\frac{\sum_{i,j}K_{ij}^2 E_{ij}}{\sum_{i,j}K_{ij}^2}\\
&=\frac45+\frac1{10}\big[p(E_{QA}+E_{RB})+(1-p)(E_{QB}+E_{RA})\big].
\end{aligned}
$$

For fixed distances and scale, the change from $q$ to $p$ is exactly $(p-q)/10$ times the difference of the two assignment sums. If they tie, varying $p$ has no effect. The score lies in $(4/5,1]$, equals one at $t=0$, and satisfies $|S(p)-S(q)|\le |p-q|/5$. For example, a 0.1 change in matching probability can move this score by at most 0.02. The bound applies to this ratio before any logarithm or rescaling.

## Verification and limits

[Kernel.lean](Kernel.lean) proves symmetry and positivity by finite quadratic forms. [Weights.lean](Weights.lean) checks normalization and the two assignments. [Distance.lean](Distance.lean) proves the exponential formula and sensitivity. [Scaling.lean](Scaling.lean) checks trace normalization and sharpness.

The derivation assumes real arithmetic. Positivity applies to the displayed four-point kernel. No property of an arbitrary matrix of distances, statistical independence, information estimate, training dynamics or transfer follows. If distances also vary with the matching parameter, the fixed-distance sensitivity statement does not apply.

Use Lean 4.23.0 with built Mathlib v4.23.0 and dependencies on LEAN_PATH. Run **bash proof.sh** here. The script treats warnings as errors, checks 41 theorem names against the axiom audit and permits only propext, Classical.choice and Quot.sound.
