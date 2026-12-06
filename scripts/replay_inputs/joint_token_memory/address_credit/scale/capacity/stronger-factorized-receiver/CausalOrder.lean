import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CausalOrder

/-- Pooling two position-tagged words additively erases their assignment. -/
theorem additive_tags_erase_swap (x y position₁ position₂ : ℝ) :
    ((x + position₁) + (y + position₂)) / 2 =
      ((y + position₁) + (x + position₂)) / 2 := by
  ring

/-- Multiplicative binding exposes the swap when both contrasts are nonzero. -/
theorem bound_swap_gap (x y position₁ position₂ : ℝ) :
    (position₁ * x + position₂ * y) - (position₁ * y + position₂ * x) =
      (position₁ - position₂) * (x - y) := by
  ring

theorem bound_swap_distinguishable (x y position₁ position₂ : ℝ)
    (words : x ≠ y) (positions : position₁ ≠ position₂) :
    position₁ * x + position₂ * y ≠ position₁ * y + position₂ * x := by
  intro equal
  have gap : (position₁ * x + position₂ * y) - (position₁ * y + position₂ * x) ≠ 0 := by
    rw [bound_swap_gap]
    exact mul_ne_zero (sub_ne_zero.mpr positions) (sub_ne_zero.mpr words)
  exact gap (sub_eq_zero.mpr equal)

/-- A fine cell with zero mean residual obeys the conditional squared-error
decomposition for any scalar prediction that is constant on this cell. -/
theorem cell_squared_error {ι : Type*} (s : Finset ι) (p target : ι → ℝ)
    (mean prediction : ℝ) (centered : ∑ i ∈ s, p i * (target i - mean) = 0) :
    (∑ i ∈ s, p i * (target i - prediction)^2) =
      (∑ i ∈ s, p i * (target i - mean)^2) +
      (∑ i ∈ s, p i) * (mean - prediction)^2 := by
  have step :
      (∑ i ∈ s, p i * (target i - prediction)^2) =
      ∑ i ∈ s, (p i * (target i - mean)^2 +
        (p i * (target i - mean)) * (2*(mean - prediction)) +
        p i * (mean - prediction)^2) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [step]
  simp only [Finset.sum_add_distrib, ← Finset.sum_mul, centered, zero_mul, add_zero]

/-- Sum the decomposition across cells of a finite fine representation.
A prediction from any deterministic coarsening is constant on each fine cell. -/
theorem fine_risk_gap {κ ι : Type*} (cells : Finset κ) (support : κ → Finset ι)
    (p target : κ → ι → ℝ) (mean prediction : κ → ℝ)
    (centered : ∀ c ∈ cells, ∑ i ∈ support c, p c i * (target c i - mean c) = 0) :
    (∑ c ∈ cells, ∑ i ∈ support c, p c i * (target c i - prediction c)^2) =
      (∑ c ∈ cells, ∑ i ∈ support c, p c i * (target c i - mean c)^2) +
      ∑ c ∈ cells, (∑ i ∈ support c, p c i) * (mean c - prediction c)^2 := by
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun c hc =>
    cell_squared_error (support c) (p c) (target c) (mean c) (prediction c) (centered c hc))

theorem gap_nonnegative {κ ι : Type*} (cells : Finset κ) (support : κ → Finset ι)
    (p : κ → ι → ℝ) (mean prediction : κ → ℝ)
    (mass : ∀ c ∈ cells, ∀ i ∈ support c, 0 ≤ p c i) :
    0 ≤ ∑ c ∈ cells, (∑ i ∈ support c, p c i) * (mean c - prediction c)^2 :=
  Finset.sum_nonneg (fun c hc =>
    mul_nonneg (Finset.sum_nonneg (mass c hc)) (sq_nonneg _))

#print axioms additive_tags_erase_swap
#print axioms bound_swap_distinguishable
#print axioms fine_risk_gap
#print axioms gap_nonnegative

end CausalOrder
