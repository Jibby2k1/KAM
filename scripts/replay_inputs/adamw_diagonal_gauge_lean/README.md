# AdamW under an exact positive coordinate rescaling

Let a parameter use the equivalent coordinate $w'=a w$ for $a>0$. Under the corresponding loss, the gradient transports as $g'=g/a$. Lean verifies that Adam's first and second moment updates and bias corrections transport as $m'=m/a$ and $v'=v/a^2$. A clipping multiplier computed in the same coordinate system and then applied to both gradients also commutes with the rescaling.

Write the conventional scalar AdamW update using bias-corrected moments as

\[
w^+=(1-\eta\lambda)w-\eta\frac{m}{\sqrt v+\epsilon}.
\]

The transformed hyperparameters are

\[
\eta'=a\eta,\qquad \epsilon'=\epsilon/a,\qquad \lambda'=\lambda/a.
\]

They preserve $w'^+=a w^+$. The factors apply to each coordinate independently. Lean verifies the equivalence across a finite sequence with varying learning rates and bias corrections and arbitrary correctly transported gradients. An implementation can compute the update in canonical coordinates and move the result back. If the step size and first moment are nonzero, unchanged native hyperparameters give different real-arithmetic updates after any nontrivial rescaling and a positive stabilizer. For a positive square-root denominator and zero stabilizer, the pulled-back adaptive displacement scales exactly by $1/a$. With reciprocal factors in a bilinear reader, the same native step takes two initially identical products to $49/64$ and $31/64$.

This is a real-arithmetic claim. Fused kernels, BF16 rounding, routing ties, and performing norm clipping in transformed coordinates require separate checks. The proof models each update after its gradient is supplied. A full loss and model supply the needed gradient relation, including through discrete route selection wherever the evaluated route stays fixed and the derivative applies. Convergence and comparisons between architectures require separate results.

Run `sh check.sh "$mathlib" "$lean" "$lake"` to compile with Lean 4.23.0, Mathlib v4.23.0 and warnings as errors. The audit covers all 15 statements. An independent rational-number fixture checks scalar cases, a trajectory with varying rates and corrections, and the explicit bilinear witness. [Lean source](AdamWDiagonalGauge.lean) · [Compiler audit](lean-audit.txt)
