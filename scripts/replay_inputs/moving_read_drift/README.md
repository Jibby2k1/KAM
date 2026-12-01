# Drift under moving read protection

Let the value state follow \(w_{t+1}=w_t+\delta_t\). A protection rule at step \(t\) chooses a current read coefficient \(c_t\) and enforces \(\langle c_t,\delta_t\rangle=0\). It can enforce the same condition by choosing \(c_t\) inside a protected span and the update orthogonal to that span.

For an immutable historical coefficient \(c\), the endpoint drift telescopes to

\[
\langle c,w_N\rangle-\langle c,w_0\rangle
=\sum_{t<N}\langle c-c_t,\delta_t\rangle.
\]

Its magnitude is bounded by \(\sum_{t<N}\|c-c_t\|\,\|\delta_t\|\). The bound is attained in a one-step example with a nonzero current read and a nonzero update. [Lean source](MovingReadDrift.lean)

If the evaluated read itself changes, the per-step output difference is

\[
\langle c_{t+1},w_{t+1}\rangle-\langle c_t,w_t\rangle
=\langle c_t,\delta_t\rangle+
  \langle c_{t+1}-c_t,w_{t+1}\rangle.
\]

Exact protection sets the first term to zero. The coefficient-change term still contributes, with absolute endpoint bound \(\sum_{t<N}\|c_{t+1}-c_t\|\,\|w_{t+1}\|\). A two-coordinate example starts from zero, protects the first coordinate while updating the second, then protects the second while updating the first. Each current read is preserved during its update, and both the historical and realized endpoint readouts increase by one.

These statements hold for exact real scalar reads on a given value path. Applying them to learned routes requires measuring or controlling coefficient movement and stepwise orthogonality. [Fixed-span companion](../projected_read_drift/README.md)

## Verification

Lean 4.23.0 compiled the source with warnings as errors. The ten-theorem audit contains only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/moving_read_drift/check.sh "$mathlib" "$lean" "$lake"
```
