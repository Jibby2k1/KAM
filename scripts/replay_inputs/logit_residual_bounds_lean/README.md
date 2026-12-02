# E048 · Softmax loss under a nonadditive logit residual

For fixed finite class logits `x`, gold label `g` and residual `r`, the exact NLL change is `log Eₚ[exp(rⱼ − r_g)]`, with `p = softmax(x)`. The minimum and maximum gold-centered residual enclose this change. If these extrema differ, every finite softmax assigns positive mass to both witnesses and the change lies strictly between them. A two-class construction realizes every interior change for centered residuals `[0,d]` with `d > 0`, so the endpoints can be approached arbitrarily closely. Finite softmax assigns strictly positive class mass throughout this construction. [Lean statements](LogitResidualBounds.lean)

The observed factorial interaction uses `I = NLL₁₀ + NLL₀₁ − NLL₀₀ − NLL₁₁`. Define additive counterfactual `x_add = x₁₀ + x₀₁ − x₀₀` and residual `r = x₁₁ − x_add`. Lean verifies `I_actual − I_add = NLL(x_add) − NLL(x₁₁)` and bounds this correction between `−maxⱼ(rⱼ−r_g)` and `−minⱼ(rⱼ−r_g)`. A separate constant may be added to every logit of each condition. The contrast and the gold-centered residual are invariant to these four shifts.

An exact strict-winner criterion compares `rⱼ−r_g` to the original gold margin `x_g−xⱼ` for every competitor. Strict inequality against each original margin preserves the win. The generated fixture shows that equality can produce a tie. The statements use exact real logits and one fixed class set per example. They do not establish a residual or margin bound for any experimental run. [Exact rational fixtures](rational-fixture.json)

## Standalone replay

The package includes the unchanged prior E047 source as a dependency. It checks 13 new public theorems on Lean 4.23.0 and Mathlib v4.23.0 with warnings treated as errors. The new audit reports only `propext`, `Classical.choice`, and `Quot.sound`. [Axiom audit](lean-audit.txt)

```sh
./check.sh "$MATHLIB_CHECKOUT" "$LEAN_EXECUTABLE" "$LAKE_EXECUTABLE"
```
