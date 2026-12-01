# Local orientation from known-sign controls

A repeated anchor observation of the form \(z_j=s m_j\) has an orientation ambiguity when the reference signs are unknown. Replacing \(s\) and every \(m_j\) by their negatives leaves the entire observation stream unchanged. The checked collision applies to any number of repetitions and any deterministic raw-only estimator.

Known positive controls can also be ambiguous if there is no error bound. The checked example uses \(m_j=1\) for every control and observes \(z_j=1\) everywhere. One world has orientation \(+1\) and zero error. The other has orientation \(-1\) and a shared additive error of 2. Both produce the same data. [Lean source](KnownSignControls.lean)

For a fixed set of controls with known reference signs, the useful guarantee is pointwise. If \(|z_j-s m_j|<|m_j|\), then the observed sign multiplied by the known reference sign equals the orientation. A strict majority of such controls uniquely identifies the orientation, regardless of dependence among all errors. A two-control example with exactly half agreement admits both orientations under one allowed sign error. The recovered orientation aligns exact coordinates, and preserves the sign of a noisy coordinate when its own error stays below its margin.

The argument certifies sign alignment for the fixed controls and any target sharing their orientation. It assumes the stated strict pointwise guarantees for the certified controls. Semantic agreement of independent pairs and probabilistic calibration of new groups require separate evidence. [Anchor perturbation certificate](../anchor_margin_stability/README.md) · [Grouped calibration semantics](../grouped_calibration_order_statistic/README.md)

## Verification

Lean 4.23.0 compiled the pinned dependencies and new module with warnings treated as errors. The eleven-theorem audit uses only standard axioms. [Axiom audit](lean-audit.txt)

```sh
sh scripts/replay_inputs/known_sign_controls/check.sh "$mathlib" "$lean" "$lake"
```
