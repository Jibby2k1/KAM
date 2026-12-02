# Exact bounds for norm-restored cross-gradient edits

E360 caps the cross-gradient edit before radial norm restoration. The prospective design is identified by SHA-256 4bbf77e3d34f1aa4025e4fd4556b697f3a829fca41ab42b4c603b32496b1ba01. This package checks the exact normed geometry in a real inner product space. The archived model, optimization code and generated acceptance experiments are outside the proof.

Let $g$ be the reference gradient, $v$ the cross contribution, and $R=\lVert g\rVert>0$. Use $a=\min(1,R/(2\lVert v\rVert))$ for nonzero $v$ and $a=1$ for zero $v$. The proof treats $a$ as a fixed scalar at this state.

- The cap gives $\lVert av\rVert\le R/2$. Both $g+av$ and $g-av$ have norms in $[R/2,3R/2]$ and remain nonzero. Their radial scales lie in $[2/3,2]$ and restore both norms exactly to $R$.
- The choices $v=g$ and $v=-g$ attain both radial and scale endpoints in opposite orders. Those examples recover exactly the same restored vector $g$ in both arms.
- The restored directions coincide exactly when $v$ is a real scalar multiple of $g$. The cap keeps both collinear endpoints on the positive ray. A nonzero reference guarantees $a>0$ and positive scales, so coincident restored directions force collinearity.
- For an orthogonal $v$, both arms have the same scale $s$. The restored distance is $2sa\lVert v\rVert$, strictly positive for nonzero $v$. The exact witness $g=(12,0), v=(0,5)$ yields relative distance $10/13$. Another generated witness is nonzero and orthogonal yet falls below E360's two percent separation threshold.

The proof does not differentiate the strength, establish unchanged forward bits, verify the FP32 recomputation, or guarantee passage of the measured direction-separation test. It leaves the optimizer, empirical eligibility and trajectory to the experiment. The earlier norm-restoration theorem is reused directly from NormRestoredGradient.lean, SHA-256 634b7a4fbee1831f6df64849fae61f23a1cc6703a3e6b34ec597e21b531a3dee.

## Replay

Use an existing built Mathlib v4.23.0 checkout at commit 37df177aaa770670452312393d4e84aaad56e7b6 and Lean 4.23.0. The replay checks those pins, compiles both modules and the axiom audit with warnings treated as errors, and checks every reported axiom. The 20 new named theorems use only propext, Classical.choice and Quot.sound. The reused norm-restoration result is outside this count.

    ./check.sh /path/to/mathlib /path/to/lean

The independent generated fixture tests 1,536 rational vector pairs, 3,072 exact squared norm-and-scale checks, 24 signed sharp witnesses, capped and uncapped orthogonal cases, and the below-threshold example. It retains no native records, model weights or fitted results.
