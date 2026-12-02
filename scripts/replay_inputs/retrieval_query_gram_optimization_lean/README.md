# Query Gram geometry and optimizer leakage

Write B = QW for the effective coefficient table of a dense residual over a finite frozen template catalog. For a differential G in coefficient space and a perturbation Δ of W, the Frobenius product ⟨G,QΔ⟩ equals ⟨QᵀG,Δ⟩. Thus an ordinary dense step W′ = W − ηQᵀG induces

> B′ = B − η(QQᵀ)G.

The Gram mixes template gradients. A gradient on one row can move an inactive row even when the catalog has independent rows. If QS = I, the lifted direct update W′ = W − ηSG instead gives B′ = B − ηG. Solving the row Gram for A with (QQᵀ)A = I gives S = QᵀA. Dense ordinary descent agrees with every direct coefficient gradient exactly when the row Gram is the identity. For two independent rows (1,0), (1,1), an active gradient of one on the first template moves the second template by −η under dense descent. The lifted update preserves the second row exactly. The rational replay chooses a starting second-row margin 1/8 and step 1/4, giving −1/8 under ordinary descent and 1/8 under the lifted update. These statements use a fixed catalog and exact matrix arithmetic.

At the first bias-corrected adaptive data step with zero prior moments, a leakage gradient of size |g| changes a coordinate by magnitude η|g|/(|g|+ε). This excludes independent weight decay. For positive η and ε, a gradient larger than ε in magnitude already moves the coordinate by more than half the learning rate. If |g| ≤ δ, the sharp envelope is ηδ/(δ+ε), reached at |g| = δ. This exact scalar calculation explains how a nominally tiny observed mixing entry can activate a formally zero optimizer direction. It makes no claim about the floating-point origin of a particular leak or its long-time dynamics.

## Replay

Run `./check.sh "$MATHLIB" "$LEAN" "$PYTHON"` with Lean 4.23.0, Mathlib v4.23.0 pinned at `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11. The replay recompiles all 14 theorems with warnings as errors, verifies standard axiom use and checks a separate exact rational implementation. The rational reference uses 64 rectangular catalogs, 256 matrix identities and 63 first-step magnitude checks. It also replays the inactive-sign reversal numerically with exact fractions. No native labels, ranking inputs or checkpoints are needed.
