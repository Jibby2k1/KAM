# E062 odd closed walks and additive latent identifiability

An observation on a directed edge a to b is the sum of two latent values, f(a) + f(b). The source defines a walk indexed by its edge count. With exact observations, the latent difference between two candidates changes sign on every edge, so an odd closed walk of length L gives δ(a) = −δ(a). Over a field with 2 ≠ 0, the base vertex is fixed and every vertex reachable from it is fixed. A loopless directed triangle supplies a concrete self-pair-free certificate. This extends the repository's self-pair and reachability theorem without depending on it at compile time.

If every edge crosses a two-color partition, adding a shift on one side and its negative on the other preserves all observed sums. Any nonzero shift changes every vertex. A separate theorem covers constant shifts by two-torsion, which explains why the field assumption cannot be replaced by characteristic different from two for arbitrary rings with zero divisors.

For real latents with per-edge disagreement at most ε, the length-n alternating residual has magnitude at most nε. An odd closed walk of length L then gives |δ(a)| ≤ Lε/2. A further walk of length d gives |δ(v)| ≤ Lε/2 + dε. The Lean triangle attains 3ε/2 at ε = 1. The separate rational fixture attains both the anchoring and path terms across 96 odd-cycle and tail configurations.

The independent Python check enumerates all 1,099 loopless undirected graphs through five vertices and all 64 loopless directed graphs on three vertices. It compares doubled-graph parity search, exhaustive two-colorings and exact signless-incidence elimination over the rationals and prime fields of orders 2, 3 and 5. It checks 255,981 integer deviation vectors and the real error inequalities using exact integer arithmetic. A directed acyclic triangle illustrates that a directed odd closed walk is a sufficient certificate even when other observation relations are identifiable by a different argument.

The statements concern the exact additive observation model and its real per-edge error extension. They provide no result about modular neural-network training or latent uniqueness in a more general model.

## Replay

Use Lean 4.23.0, built Mathlib v4.23.0 at commit 37df177aaa770670452312393d4e84aaad56e7b6 and Python 3.10 or newer.

    sh check.sh /path/to/built/mathlib /path/to/lean python3.11

The replay compiles the source and named audit with warnings treated as errors, checks the allowed axiom set and reproduces the generated fixture. [Lean source](ModularOddWalkIdentifiability.lean) · [Named axiom audit](lean-audit.txt) · [Exhaustive receipt](exact-fixture.json) · [Verification record](verification.txt)
