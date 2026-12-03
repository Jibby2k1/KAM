# E673 · What a hidden midpoint and a matched rounding stencil can identify

Two matched endpoint trajectories supply a midpoint at every complete residual boundary. Let G map the preceding boundary to the next, S be the unchanged suffix from the next boundary to a selected output margin, and x₀,x₁ be the earlier endpoint states. Write m=(x₀+x₁)/2 and n=(G(x₀)+G(x₁))/2. The difference between earlier and later midpoint deficits is exactly

```text
S(G(m)) − S(n).
```

The endpoint reference cancels. Signed differences telescope over the complete sequence of cuts. For an affine suffix, the local term is the projection of the hidden defect G(m)−n onto the readout. It can be zero for a nonzero hidden defect. Distinct nonzero segment effects can also cancel. In the exact fixture, squaring positive endpoints 1 and 7 and then taking square roots leaves the entire model affine on those inputs. The intermediate midpoint is 25 and maps to 5, giving adjacent signed effects −1 and +1. The theorem concerns the specified transported comparison and does not identify a neuron, layer path or semantic variable. [Activation patching and interpretation](https://arxiv.org/abs/2404.15255)

## Use two rounded stencils as a selectivity test

Two finite weighted input stencils can have exactly the same distribution in every coordinate and a different joint distribution. Every readout that is a sum of single-coordinate functions then has the same weighted score on the two stencils. This holds even when every component function is nonlinear. A change in exact weighted score therefore witnesses nonadditive dependence in the chosen coordinates of the observed suffix response, subject to the equality of the actual coordinate laws and fixed model/runtime. For a quadratic response the diagonal terms cancel and a cross term measures a change in the mixed second moment. Centering the cross term at any shared origin leaves its difference unchanged. This observation is a special finite calculation for matched marginal couplings. [Multi-marginal transport and joint couplings](https://www.numdam.org/item/M2AN_2015__49_6_1771_0/)

A zero difference between one pair of couplings does not establish additive structure. The generated fixture uses binary x, y, z. In one law set z=x, and in the other set z=1−x. The laws agree on each coordinate, change the mean of xz by one-half, and leave the nonlinear, nonadditive xy unchanged.

There is a converse when all couplings are available on a full product space. Anchor at b and choose any state x in d nonempty coordinates. Give one sample to x and d−1 to b. Compare with the d states that each move only one coordinate from b to x. Each coordinate has the same multiset in both arms. Equality for all x forces

```text
F(x) = F(b) + Σᵢ [F(b with coordinate i set to xᵢ) − F(b)].
```

Conversely, this form protects the weighted score under every equal-marginal comparison. The exact construction is a logical witness on a complete product, whereas a physical stencil chooses only a small number of couplings. Coordinate separability depends on the chosen basis. For BF16, exact equality of packaged coordinate laws must include any representation distinction the physical suffix can read, such as signed zero. A finite computed contrast does not, by itself, identify real-arithmetic curvature along a nominal ray.

## Replay

With built Lean 4.23.0 and Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, use

```sh
sh check.sh /absolute/mathlib /absolute/lean /absolute/python3
```

The checker verifies 17 statements under the standard axiom audit. The independent Fraction fixture tests matched three-coordinate stencils, both positive and uninformative contrasts, signed segment cancellation, and a latent defect invisible to the selected head.
