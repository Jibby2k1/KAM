import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

/-!
The selected support index is fixed in both differentiations. Slots are
summed separately, so multiple slots at the same support all contribute.
The identities are over real scalars and specify the reduction without a
floating-point accumulation order.
-/

namespace KAM.IndexedValueAdjoints

open scoped BigOperators

variable {Token Slot Support Feature : Type*}
variable [Fintype Token] [Fintype Slot] [Fintype Support] [Fintype Feature] [DecidableEq Support]

/-- The weighted indexed read at one token and feature. -/
noncomputable def weightedRead (index : Token → Slot → Support) (weight : Token → Slot → ℝ)
    (values : Support → Feature → ℝ) (token : Token) (feature : Feature) : ℝ :=
  ∑ slot, weight token slot * values (index token slot) feature

/-- The transpose of the fixed-weight read, accumulating all matching slots. -/
noncomputable def valueScatter (index : Token → Slot → Support) (weight : Token → Slot → ℝ)
    (gradient : Token → Feature → ℝ) (support : Support) (feature : Feature) : ℝ :=
  ∑ token, ∑ slot, if index token slot = support then weight token slot * gradient token feature else 0

/-- The slot-weight pullback is the feature inner product with the selected value. -/
noncomputable def weightPullback (index : Token → Slot → Support)
    (values : Support → Feature → ℝ) (gradient : Token → Feature → ℝ)
    (token : Token) (slot : Slot) : ℝ :=
  ∑ feature, gradient token feature * values (index token slot) feature

private theorem group_indexed_sum {Use : Type*} [Fintype Use]
    (index : Use → Support) (source : Use → ℝ) (values : Support → ℝ) :
    (∑ u, source u * values (index u)) =
      ∑ p, (∑ u, if index u = p then source u else 0) * values p := by
  calc
    _ = ∑ u, ∑ p, (if index u = p then source u else 0) * values p := by
      refine Finset.sum_congr rfl fun u _ => ?_
      simp [ite_mul]
    _ = ∑ p, ∑ u, (if index u = p then source u else 0) * values p := Finset.sum_comm
    _ = _ := by simp only [Finset.sum_mul]

/-- Contract a value perturbation against output gradients by scattering their
    weighted contributions to the selected supports. -/
theorem value_adjoint (index : Token → Slot → Support) (weight : Token → Slot → ℝ)
    (gradient : Token → Feature → ℝ) (delta : Support → Feature → ℝ) :
    (∑ feature, ∑ token, gradient token feature * weightedRead index weight delta token feature) =
      ∑ feature, ∑ support, valueScatter index weight gradient support feature * delta support feature := by
  unfold weightedRead valueScatter
  refine Finset.sum_congr rfl fun feature _ => ?_
  calc
    _ = ∑ token, ∑ slot, (weight token slot * gradient token feature) * delta (index token slot) feature := by
      refine Finset.sum_congr rfl fun token _ => ?_
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun slot _ => by ring
    _ = _ := by
      simpa only [Fintype.sum_prod_type] using
        group_indexed_sum (fun use : Token × Slot => index use.1 use.2)
          (fun use => weight use.1 use.2 * gradient use.1 feature) (fun support => delta support feature)

omit [Fintype Support] [DecidableEq Support] in
/-- The adjoint in weight space preserves every selected slot independently. -/
theorem weight_adjoint (index : Token → Slot → Support) (values : Support → Feature → ℝ)
    (gradient : Token → Feature → ℝ) (delta : Token → Slot → ℝ) :
    (∑ feature, ∑ token, gradient token feature * weightedRead index delta values token feature) =
      ∑ token, ∑ slot, weightPullback index values gradient token slot * delta token slot := by
  unfold weightedRead weightPullback
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun token _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun slot _ => ?_
  rw [Finset.sum_mul]
  exact Finset.sum_congr rfl fun feature _ => by ring

/-- The value-table directional derivative of the contracted read is its scatter-add
    gradient contracted with the value perturbation. -/
theorem value_direction_derivative (index : Token → Slot → Support) (weight : Token → Slot → ℝ)
    (values delta : Support → Feature → ℝ) (gradient : Token → Feature → ℝ) (atScale : ℝ) :
    HasDerivAt
      (fun scale => ∑ feature, ∑ token, gradient token feature *
        weightedRead index weight (fun support d => values support d + scale * delta support d) token feature)
      (∑ feature, ∑ support, valueScatter index weight gradient support feature * delta support feature) atScale := by
  rw [← value_adjoint]
  apply HasDerivAt.fun_sum (u := Finset.univ)
  intro feature _
  apply HasDerivAt.fun_sum (u := Finset.univ)
  intro token _
  unfold weightedRead
  apply HasDerivAt.const_mul
  apply HasDerivAt.fun_sum (u := Finset.univ)
  intro slot _
  apply HasDerivAt.const_mul
  simpa only [id_eq, one_mul] using
    (((hasDerivAt_id atScale).mul_const (delta (index token slot) feature)).const_add
      (values (index token slot) feature))

omit [Fintype Support] [DecidableEq Support] in
/-- The weight directional derivative contracts slotwise feature inner products
    with the weight perturbation. -/
theorem weight_direction_derivative (index : Token → Slot → Support) (weight delta : Token → Slot → ℝ)
    (values : Support → Feature → ℝ) (gradient : Token → Feature → ℝ) (atScale : ℝ) :
    HasDerivAt
      (fun scale => ∑ feature, ∑ token, gradient token feature *
        weightedRead index (fun t slot => weight t slot + scale * delta t slot) values token feature)
      (∑ token, ∑ slot, weightPullback index values gradient token slot * delta token slot) atScale := by
  rw [← weight_adjoint]
  apply HasDerivAt.fun_sum (u := Finset.univ)
  intro feature _
  apply HasDerivAt.fun_sum (u := Finset.univ)
  intro token _
  unfold weightedRead
  apply HasDerivAt.const_mul
  apply HasDerivAt.fun_sum (u := Finset.univ)
  intro slot _
  apply HasDerivAt.mul_const
  simpa only [id_eq, one_mul] using
    (((hasDerivAt_id atScale).mul_const (delta token slot)).const_add (weight token slot))

omit [Fintype Support] [Fintype Feature] in
/-- If all slots choose the same support, every weight contributes to its gradient. -/
theorem duplicate_slots_accumulate (support : Support) (weight : Token → Slot → ℝ)
    (gradient : Token → Feature → ℝ) (feature : Feature) :
    valueScatter (fun _ _ => support) weight gradient support feature =
      ∑ token, (∑ slot, weight token slot) * gradient token feature := by
  simp only [valueScatter, if_true, Finset.sum_mul]

omit [Fintype Support] [Fintype Feature] in
/-- An unselected support receives no contribution. -/
theorem unused_support_zero (index : Token → Slot → Support) (weight : Token → Slot → ℝ)
    (gradient : Token → Feature → ℝ) (support : Support) (feature : Feature)
    (unused : ∀ token slot, index token slot ≠ support) :
    valueScatter index weight gradient support feature = 0 := by
  simp [valueScatter, unused]

end KAM.IndexedValueAdjoints
