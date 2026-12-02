import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Normed.Field.Basic
import Mathlib.Tactic.Linarith

/-!
### A balanced option cycle cancels fixed answer-slot bias

For each choice, an equivalence maps presentation to slot. The theorem
allows any number of positions and any additive shift shared within a row.
Context- and presentation-dependent interactions are modeled separately.
-/

namespace KAM.ChoiceRotation

open scoped BigOperators

variable {S : Type*} [Fintype S]

noncomputable def pooled {C : Type*} (present : C → S ≃ S)
    (content : C → ℝ) (bias rowShift : S → ℝ) (choice : C) : ℝ :=
  ∑ r, (content choice + bias (present choice r) + rowShift r)

theorem bias_sum_constant (p : S ≃ S) (bias : S → ℝ) :
    (∑ r, bias (p r)) = ∑ r, bias r := by
  exact Fintype.sum_equiv p (fun r => bias (p r)) bias (fun _ => rfl)

theorem pooled_difference {C : Type*} (present : C → S ≃ S)
    (content : C → ℝ) (bias rowShift : S → ℝ) (a b : C) :
    pooled present content bias rowShift a - pooled present content bias rowShift b =
      (Fintype.card S : ℝ) * (content a - content b) := by
  simp only [pooled, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    bias_sum_constant]
  ring

theorem pooled_strict_order_iff {C : Type*} [Nonempty S] (present : C → S ≃ S)
    (content : C → ℝ) (bias rowShift : S → ℝ) (a b : C) :
    pooled present content bias rowShift b < pooled present content bias rowShift a ↔ content b < content a := by
  have card_pos : 0 < (Fintype.card S : ℝ) := by exact_mod_cast Fintype.card_pos
  rw [← sub_pos, pooled_difference, mul_pos_iff_of_pos_left card_pos, sub_pos]

theorem uniform_interaction_sum_error (error : S → ℝ) (bound : ℝ)
    (pointwise : ∀ r, |error r| ≤ bound) : |∑ r, error r| ≤ (Fintype.card S : ℝ) * bound := by
  calc
    _ ≤ ∑ r, |error r| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _r : S, bound := Finset.sum_le_sum (fun r _ => pointwise r)
    _ = _ := by simp [nsmul_eq_mul]

theorem pooled_margin_survives_interactions {C : Type*} [Nonempty S]
    (present : C → S ≃ S) (content : C → ℝ) (bias rowShift : S → ℝ) (a b : C)
    (eA eB : S → ℝ) (dA dB : ℝ) (boundA : ∀ r, |eA r| ≤ dA) (boundB : ∀ r, |eB r| ≤ dB)
    (margin : dA + dB < content a - content b) :
    pooled present content bias rowShift b + (∑ r, eB r) <
      pooled present content bias rowShift a + (∑ r, eA r) := by
  have ha := (abs_le.mp (uniform_interaction_sum_error eA dA boundA)).1
  have hb := (abs_le.mp (uniform_interaction_sum_error eB dB boundB)).2
  have card_pos : 0 < (Fintype.card S : ℝ) := by exact_mod_cast Fintype.card_pos
  have product := mul_lt_mul_of_pos_left margin card_pos
  rw [mul_add, ← pooled_difference present content bias rowShift a b] at product
  linarith

/-- Reversing the outer slots of three choices retains a middle-slot bias. -/
theorem two_outer_orders_retain_middle_bias
    (middle outer firstSlot middleSlot lastSlot shift₁ shift₂ : ℝ) :
    ((middle+middleSlot+shift₁)+(middle+middleSlot+shift₂))/2 -
      ((outer+firstSlot+shift₁)+(outer+lastSlot+shift₂))/2 =
      middle-outer + (middleSlot-(firstSlot+lastSlot)/2) := by
  ring

end KAM.ChoiceRotation
