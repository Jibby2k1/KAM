# Exact rotary addressing and the softmax concentration limit

Give a query its exact target address $t$ and represent a key address $k$ as a rotary angle. One pair of coordinates scores $\cos(\omega(k-t))$, which is unchanged by a common integer shift of both addresses.

The target scores 1. For distinct integer $k$ and $t$, their distance is at least one. When $\omega>0$ and the tested absolute phases are at most $\pi$, cosine decreases over the whole required range. Every non-target score is at most $\cos(\omega)$ and the unique top-one margin is at least $\delta=1-\cos(\omega)$. An adjacent key attains the bound. A frequency of $2\pi$ gives an exact adjacent collision if the phase range assumption is dropped.

For inverse temperature $\beta\ge0$ and $m$ distractors in range, the target weight is at least
\[
\frac{1}{1+m e^{-\beta\delta}}.
\]
If an adjacent key is present, that same weight is at most $1/(1+e^{-\beta\delta})$. At frequency $\pi/(N-1)$, a width-80 one-block example has margin about $7.91\times10^{-4}$. At widths 4,096 and 8,192 the margins are about $2.94\times10^{-7}$ and $7.36\times10^{-8}$. The corresponding necessary inverse temperatures for 90% weight in the presence of a neighbor are about $2.78\times10^3$, $7.47\times10^6$ and $2.99\times10^7$.

The exact address can be supplied arithmetically as $t=q-(4+8h+l)$ in the delayed-copy fixture. It is independent of which digit pairs appeared in fitting. The proof concerns scores on supplied addresses, positive margins in exact arithmetic, and single-frequency softmax. The learned decoder and its arithmetic are measured independently. [The held-out decoder comparison](../contextual_qk_rotary_copy_transfer/README.md)

Ten statements compile on Lean 4.23.0 with Mathlib v4.23.0 and warnings as errors. [Source](RotaryTypedAddress.lean) · [Axiom audit](lean-audit.txt)

~~~sh
sh scripts/replay_inputs/rotary_typed_address/check.sh "$mathlib" "$lean" "$lake"
~~~
