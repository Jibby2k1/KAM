# Sharp stopping certificates for unseen answer-layout scores

E359 formalizes a rule that can stop before evaluating an unseen layout. It builds on E354's exact winner definitions. E354 compares already computed parity pools. E359 needs a separately justified bound on the unseen part of the pool. The prospective calibration design and its assumptions are recorded separately.

## What was proved

Given an inference-visible proxy score vector $P$ and a fixed set of unseen layouts $U$, suppose each unseen layout $v$ has nonnegative weight $w_v$. Each unseen coordinate differs from its frozen prediction by a shared within-layout shift $c_v$ plus a coordinate error with magnitude at most $\rho_{vi}$. The shared shifts cancel in each candidate comparison.

The exact remaining error set is the coordinate box with radius $B_i=\sum_{v\in U}w_v\rho_{vi}$ for each candidate $i$, under independently realizable layout and candidate errors. The proof gives a proportional witness for every vector in that box, handled separately when a radius is zero. A single adversarial completion attains the lower margin $P_w-P_j-B_w-B_j$ for every rival $j$ simultaneously.

- A strict winner is guaranteed exactly when every lower margin is positive.
- The earliest-original canonical winner is guaranteed exactly when each lower margin is positive against earlier rivals and nonnegative against later rivals. Equality against later rivals permits a tie and preserves the canonical choice only.
- A direct winner-to-rival margin bound $Q_j$ on one unseen parity gives an exact $Q_j/2$ threshold in the full center. The separate direct-margin sharpness theorem assumes only those winner-to-rival restrictions. Additional joint constraints may shrink the uncertainty set.
- Pointwise error budgets compose additively. A partial completion preserves the old guarantee when the recentering cost plus the remaining budget fits within the old budget at every candidate. The proof gives an explicit one-layout update that spends the charged error and removes that layout’s old radius.

The proof establishes conditional correctness for the stated nominal score target. Tightness assumes all coordinate combinations are possible. Shared or otherwise correlated errors can give a smaller effective margin envelope. The test neither certifies an estimated bound on a new item nor verifies a separate floating-point fallback. No guarantee on accepted-only error, NLL, full tie sets, model quality or latency is implied. The prospective grouped calibration gate would require a separate independent cohort and corresponding exchangeability assumptions.

## Replay

Use the already built Mathlib v4.23.0 cache and Lean 4.23.0. The proof depends on byte-verified E354 ChoiceRotation and CyclicChoicePooling, which are reused without adding them to the theorem count.

```sh
./check.sh /path/to/mathlib /path/to/lean
```

The standalone replay verifies Mathlib commit 37df177aaa770670452312393d4e84aaad56e7b6 and the package hashes. It compiles both dependencies, the new proof, and its audit with warnings treated as errors. The 23 new public theorems use only propext, Classical.choice and Quot.sound.

The independent generated test checks 10,125 coordinate-box winner cases, 28,080 weighted completion corners, 1,152 simultaneous outer-margin extrema, 192 aggregate-box constructions, 110 successful stage refinements and 1,536 direct half-weight cases. It explicitly tests ties against earlier and later candidates, common-error correlation, and a failure under arbitrary recentering despite a smaller radius. No native record, reader result, source text, label or repository mutation was used.
