# Stationarity at zero inward weights on balanced binding

The four input views have the form \(n+s_1u+s_2v\), where \(n\) is shared within each quartet and the two factors take all four sign combinations. The target label is \(s_1s_2\). The inward map is initially zero, the activation satisfies \(\phi(0)=0\), and the starting outward weights may take any values.

The proof differentiates each scalar score along an arbitrary joint parameter line. The outward update multiplies \(\phi(0)\) and vanishes from the first variation. The remaining response is linear in the input. Its signed quartet average cancels the shared nuisance and both single-factor terms. All four initial scores are zero, so any common smooth penalty on signed margins has the same derivative multiplier in all four views. The balanced loss therefore has directional derivative zero in every declared parameter direction.

The file specializes this result to SiLU with the full logistic margin loss and to the target-driven signed-margin term measured in the generated gradient assay. It also checks that fixed weighted sums of complete quartet losses retain stationarity. The assumptions describe exact zero weights and balanced exposure. Learning away from zero, optimizer updates, partially observed quartets, and natural language transfer require separate evidence.

The existing parity and adapter results provide the algebraic and initialization context. The stronger 4-unit SiLU sign representation remains in the existing construction. [Parity analysis](../../../docs/research/InteractionOrder.lean) · [Adapter initialization](../../../docs/research/AdapterInitialization.lean) · [SiLU sign construction](../../../docs/research/SiLUBinding.lean)

## Recompile

Use the pinned Mathlib checkout and Lean 4.23.0. The standalone verifier recompiles with `-DwarningAsError=true` and runs `#print axioms` on all six public declarations.

```bash
python3 -B scripts/replay_inputs/balanced_binding_initialization_lean/verify_lean.py \
  --mathlib "$MATHLIB_CHECKOUT" --lake "$LEAN_LAKE" --out "$NEW_RECEIPT"
```

The checked declarations use only the standard axioms `Classical.choice`, `Quot.sound`, and `propext`. [Compiler and axiom receipt](lean-audit.txt)
