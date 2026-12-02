# Norm-matched factor gradient descent

At one fixed parameter state let the two nonzero factor gradients on shared encoder parameters be $g_0=a u$ and $g_1=b v$, with $a,b>0$ and unit directions $u,v$. Write $\rho=\langle u,v\rangle$. For a step $-\eta d$ with $\eta>0$, the two first-order loss changes are $-\eta a\langle u,d\rangle$ and $-\eta b\langle v,d\rangle$.

The attainable normalized alignments $p=\langle u,d\rangle$ and $q=\langle v,d\rangle$ for $\|d\|\le R$ satisfy

$$
p^2-2\rho pq+q^2\le (1-\rho^2)R^2.
$$

When $|\rho|<1$, any point in this ellipse is realized by a direction in the span of $u,v$. Take coefficients $(p-\rho q,q-\rho p)/(1-\rho^2)$. The proof checks the exact span identity and proves the bound for arbitrary directions. The largest achievable value of $\min(p,q)$ is $R\sqrt{(1+\rho)/2}$. When $\rho>-1$, the unit bisector scaled to radius $R$ attains it. When $\rho=-1$, the zero direction attains the zero optimum over the norm ball, and no direction strictly decreases both factors to first order. Raw loss improvements still carry their separate factors $a,b$.

For positive effective gradient contributions $x=a w_0$ and $y=b w_1$, the alignments before radial scaling are $x+\rho y$ and $\rho x+y$. Any positive normalization preserves both signs. At $\rho=-c<0$ with $c>0$, strict descent on both is equivalent to $c<x/y<1/c$. Both are strictly positive for $\rho\ge0$. The unclipped E340 inverse-root weights equalize the effective contributions and give the bisector. Weight clipping can move the direction outside the joint-descent region.

## Exact E340 witness

Use factor norms $(8,1)$ and cosine $-3/5$. E340 clips the balanced weights to $(1/2,2)$, giving effective contributions $(4,2)$. The normalized second-factor projection is $-2/5$ before positive scaling, so a negative-gradient step along the balanced auxiliary component increases that factor to first order. Both the balanced and reversed candidates match the native auxiliary norm and meet the fixed radial bounds. The independent rational fixture checks the cancellation and engagement guards. The optional replay gives this exact generated Gram matrix to the hash-pinned E340 policy and observes an active decision.

Adding the scalar-task gradient $s$ can also change the sign. For nonnegative auxiliary weight $\beta$, the smaller alignment of $s+\beta d$ is at most

$$
\frac{\langle u,s\rangle+\langle v,s\rangle}{2}
+\beta R\sqrt{(1+\rho)/2}.
$$

A nonpositive right side rules out strict joint descent for every auxiliary direction with this norm budget. These statements concern real directional derivatives at one fixed state. E340 uses AdamW, so diagnosing the actual optimizer direction requires its measured displacement. A first-order sign also leaves finite-step loss behavior open.

## What E340 measures

The frozen step forms the two teacher-factor encoder gradients from separate two-coordinate feature errors and measures their Gram matrix plus the native auxiliary norm. It applies detached weights and checks the realized auxiliary norm. The fit runner summarizes per-step factor norms, their ratio, cosine, direction separation and norm preservation separately. It also records composite gradient and actual AdamW step norms at selected ages. These summaries leave the per-step joint sign undetermined. The pinned generated L4 receipt for job 53805928 records 46 of 48 balanced edits and 47 of 48 reversed edits for each architecture. Those are policy activity counts.

A follow-up can derive both auxiliary projections from the same live Gram data and applied weights, then count joint descent and one-factor conflict by active status, arm and age. A sampled audit can additionally dot the original factor VJPs with the composite gradient and with the negative actual encoder displacement. That distinguishes auxiliary conflict, scalar-loss interference and optimizer-state effects on the same pre-update batch. It leaves held outcomes sealed.

## Verification

Run ./check.sh MATHLIB LEAN PYTHON [E340_SOURCE] with built Mathlib at commit 37df177aaa770670452312393d4e84aaad56e7b6 and Lean 4.23.0. The audit checks all 15 named theorems with warnings treated as errors and restricts axioms to propext, Classical.choice, and Quot.sound. The independent fractional fixture checks 5,750 directions and 105 mixtures. The optional policy replay reads only the three frozen source inputs whose hashes appear in the fixture source. Checkpoints, data rows and held outcomes are outside the verification scope.
