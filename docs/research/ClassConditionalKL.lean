import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace ClassConditionalKL

/-- If every within-class conditional is fixed, the joint score
    divergence equals the divergence of the class probabilities. -/
theorem fixed_conditional {C Y : Type*} (classes : Finset C) (support : C → Finset Y)
    (p q : C → ℝ) (f : C → Y → ℝ)
    (hq : ∀ c ∈ classes, q c ≠ 0)
    (hf : ∀ c ∈ classes, ∀ y ∈ support c, f c y ≠ 0)
    (normalized : ∀ c ∈ classes, ∑ y ∈ support c, f c y = 1) :
    (∑ c ∈ classes, ∑ y ∈ support c,
      p c * f c y * Real.log ((p c * f c y) / (q c * f c y))) =
    ∑ c ∈ classes, p c * Real.log (p c / q c) := by
  apply Finset.sum_congr rfl
  intro c hc
  calc
    (∑ y ∈ support c, p c * f c y * Real.log ((p c * f c y) / (q c * f c y))) =
        ∑ y ∈ support c, (p c * Real.log (p c / q c)) * f c y := by
          apply Finset.sum_congr rfl
          intro y hy
          have ratio : (p c * f c y) / (q c * f c y) = p c / q c := by
            field_simp [hq c hc, hf c hc y hy]
          rw [ratio]
          ring
    _ = (p c * Real.log (p c / q c)) * 1 := by
          rw [← Finset.mul_sum, normalized c hc]
    _ = p c * Real.log (p c / q c) := mul_one _

end ClassConditionalKL

#print axioms ClassConditionalKL.fixed_conditional
