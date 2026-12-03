# E775 · Exact forward KL removed by pinning a group mass

Let \(p\) be a positive stock row and \(q\) a positive edited row on the same finite slots. Both sum to one. For a proper nonempty group \(G\), set \(P=p(G)\) and \(Q=q(G)\). Keep the edited conditional rows inside and outside \(G\), and restore each group's stock mass:

\[
  r_i=\begin{cases}q_i P/Q & i\in G,\\
      q_i(1-P)/(1-Q) & i\notin G.\end{cases}
\]

Lean checks positivity, normalization through the two group sums, and both conditional-row identities. The exact forward KL decrement is

\[
  D_{\mathrm{KL}}(p\|q)-D_{\mathrm{KL}}(p\|r)
    = P\log(P/Q)+(1-P)\log((1-P)/(1-Q)).
\]

The term on the right is the Bernoulli KL from the stock group indicator to the edited group indicator. The proof sums \(p_i\log(r_i/q_i)\). The ratio is constant within either group. The checked chain rule also gives the remaining conditional contributions, weighted by the stock masses. Within the family that preserves the two edited conditionals, the stock group mass is the unique interior forward-KL minimizer.

For a specified slot \(y\), the change \(-\log q_y-(-\log r_y)\) is \(\log(P/Q)\) inside and \(\log((1-P)/(1-Q))\) outside. A specified slot can therefore favor a change in the opposite direction to the stock-expected log-loss decrement. These are exact finite-row statements at the chosen cut. Terminal prediction, routing changes at other sites, and trained behavior require separate measurements.

## Replay

Run `./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11` with built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6` and Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`. The checker rebuilds with warnings as errors, audits 15 public theorem statements, and reproduces the independent exact prime-factor rational fixtures.
