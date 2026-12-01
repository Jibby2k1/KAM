# Generated matrix-free predictive Fisher studies

Both studies use generated Float64 Jacobians, absolute positive class probabilities, and the predictive Fisher pullback used by the earlier LD08 audit. They compare dense class covariance and dense centered-factor solves with matrix-free products from the same centered factor. All performance intervals include factor or covariance construction and the selected solve. The inputs remain resident. One BLAS thread runs on a shared CPU. Traced peak values cover Python and NumPy allocator-tracked memory. Native workspace beyond that hook is outside their scope.

## Fixed two-pass result

The preregistered rank-four accuracy gate failed on all nine clear-gap cells even though the matrix-free products matched the exact operators. Small-gap and zero-gap controls show why rank-four vector alignment is unresolved when the boundary splits a spectral cluster. The initial run failed at JSON serialization before emitting any numerical result. Its exact runner, manifest and failure receipt preserve that history. The successful receipt used the same prespecified protocol and 27 identical generated fixture hashes.

## Residual-gated follow-up

Calibration used the preceding 27 fixtures and selected up to six range steps with a 0.0025 relative residual cutoff before generating the fresh panel. All 24 fresh cases met the follow-up accuracy rules. All six wide-gap cases accepted, and all 18 medium-gap, small-gap and tied cases took the exact fallback. The two width-384 wide-gap cells cleared the practical gate. Fallback adds the cost of the attempted range solve. The small-width timings and fallback cases remain in the archived receipts.

The randomized complement bound has a nominal per-attempt failure probability under the independent Gaussian probe model. A fresh draw is used at every attempted certificate. Exact checks verified all realized accepted complement and angle bounds on the generated panel. The Lean source checks the finite-coordinate residual bound conditional on tail eigenvalue separation and residual identities. Independence, eigendecomposition, implementation and runtime behavior are separate from that formal result. [Adaptive method and replay](adaptive/README.md)

## Verify or unpack

```sh
python3.11 -B scripts/replay_kam_generated_fisher.py verify
python3.11 -B scripts/replay_kam_generated_fisher.py prepare --work NEW_DIRECTORY
```

The wrapper validates each public digest and each decompressed receipt, checks both registered decisions against their archived numbers, and reconstructs the frozen parent and adaptive layouts. The prepared folders carry the original Python sources and the deterministic protocol and data hashes. The adaptive method README gives the commands to replay calibration and confirmation in a separate output directory. Retiming generates a fresh timing receipt.
