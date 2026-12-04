# Two-record centered key–value moment

Let the fixed weights be $p$ and $1-p$. For any real scalar slot values $x_0,x_1$, write $M(x)=p x_0+(1-p)x_1$. The shared projected key coordinates are $k_0,k_1$, and their paired projected payload coordinates are $v_0,v_1$. The centered key–value moment obeys

$$
M(kv)-M(k)M(v)=p(1-p)(k_0-k_1)(v_0-v_1).
$$

Expanding the product of means gives two same-slot terms and two crossed terms. Subtracting leaves equal coefficients $p(1-p)$ on the two same-slot products and their negatives on the crossed products. For $0<p<1$, the centered moment vanishes exactly when one of the two projected contrasts is zero. The identity itself holds for every real $p$. At either degenerate probability, the centered moment is zero because the entire read uses one slot.

Swapping the payloads at fixed keys negates the centered moment for every $p$. The key mean stays fixed and the payload mean changes by $(1-2p)(v_0-v_1)$. Equal weights therefore preserve both means exactly while the centered moment changes sign. At unequal weights and distinct payloads, the ordinary payload mean can also distinguish the swap. Adding the same offset to both key coordinates, both payload coordinates, or both leaves the centered moment unchanged.

The formula also holds coordinate by coordinate for arbitrary projected vectors. For example, key contrast $(1,0)$ and payload contrast $(0,1)$ have a zero coordinatewise product, even though each contrast is nonzero. The witnessed condition concerns the same projected feature carrying both contrasts. A subsequent readout can still discard or cancel a feature with nonzero centered moment.

The proof establishes what this fixed paired statistic retains in exact real arithmetic. How training finds the projections, whether represented arithmetic preserves the desired controls, and how a native reader responds to a particular intervention each require separate evidence.

## Replay

Run `sh check.sh /path/to/built/mathlib /absolute/path/to/lean`. Lean 4.23.0 with Mathlib 4.23.0 checks seven theorems with warnings treated as errors. The saved axiom audit contains only `propext`, `Classical.choice`, and `Quot.sound`.
