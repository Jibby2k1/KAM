# Distributed relays with silent singleton interventions

A fixed majority readout preserves the natural orientation in both signed worlds. Swapping the donor value into any one of three relay rows leaves that output unchanged. Swapping any two reverses it. For $2m+1$ signed replicas a majority readout first reverses at $m+1$ swaps. The checked normalized-attention example realizes the same response with stipulated typed values and a nonlinear endpoint. The experiment remains an exact abstract construction.

The coalition expansion gives zero singleton terms, pair terms $-2s$, and a triple term $4s$ for world $s$. More generally, when a paired joint intervention changes a fixed output by at least $\delta$ and the two singleton changes are bounded by $\epsilon_1,\epsilon_2$, the absolute mixed difference is at least $\delta-\epsilon_1-\epsilon_2$. A concrete table attains the bound. Adding a fixed direct signal of weight $\alpha$ keeps singletons silent and allows the reversing relay group to reverse the combined signal exactly when $\alpha<1/2$. The underlying coalition calculation is classical Möbius inversion. [Rota, Theory of Möbius Functions](https://link.springer.com/article/10.1007/BF00531932)

This complements causal path reachability and supplies a precise limit on extrapolating from the **single-row** E592 nomination. A prospective grouped experiment under direct-channel open and closed conditions has a separate intervention and decision. [Layerwise causal support](../layerwise_causal_support_lean/README.md) · [Original-mask nomination](../prequery_relay_nomination/README.md)

## Replay and receipts

The frozen stage verifies **20 public Lean theorems** with only standard axioms and reproduces the exact rational fixture. The verifier uses Lean 4.23.0 and a built Mathlib checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`.

```sh
sh stage-v1/check.sh "$MATHLIB" "$LEAN" python3.11
```

[Detailed note and primary references](stage-v1/README.md) · [Lean source](stage-v1/DistributedRelay.lean) · [Axiom audit](stage-v1/lean-audit.txt) · [Generated exact checks](stage-v1/exact-fixture.json)
