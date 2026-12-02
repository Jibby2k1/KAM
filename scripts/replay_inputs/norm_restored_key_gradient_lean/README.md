# Exact derivative of a norm-restored key map

Let x(t) be an input curve, y(t) the activation applied to it, and a and b their respective nonzero norms at the point of differentiation. The output is (a/b)y. Write u = y/b and let Pᵤ(v) = v − ⟨u,v⟩u remove the component parallel to u. Then

```text
d[(a/b)y]/dt = (⟨x,x′⟩/a)u + (a/b)Pᵤ(y′).
```

The first term is radial and exactly transfers the input norm derivative. The second is orthogonal to u and controls how the direction changes. Their squared norms add, so matching the input and output vector lengths does not fix local sensitivity. The scaling factor between input and activated norms applies to the tangent component. The statement follows from composition, the real Hilbert-space norm derivative along a curve, and the scalar quotient and product rules.

Lean verifies eight exact statements over a real inner-product space, including norm restoration, the derivative, and the radial and angular energy decomposition. The nonzero conditions are local to the differentiation point. A separate double-precision fixture compares the formula with central differences for coordinatewise SiLU on 60 generated directions. It exercises the same mathematical structure with finite differences. BF16 rounding and branch behavior at zero in the implementation require separate computational tests.

Use Lean 4.23.0, Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11.

```sh
sh check.sh /path/to/mathlib /path/to/lean /path/to/lake
```

[E229 fixed-exposure fit](../tinystories_norm_restored_qk/README.md) · [E239 read-time intervention](../tinystories_key_crossover_compile/README.md)
