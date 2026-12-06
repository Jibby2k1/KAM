import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace GroupedRead

/-- The first variation contributed by centered record corrections cancels
exactly under the normalized within-token weights. -/
theorem centered_score_tangent {ι : Type*} (s : Finset ι)
    (w x : ι → ℝ) (normalized : ∑ i ∈ s, w i = 1) :
    ∑ i ∈ s, w i * (x i - ∑ j ∈ s, w j * x j) = 0 := by
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, normalized, one_mul, sub_self]

/-- If the within-token weight is fixed, representative-record NLL has
the same variation in token mass as token-level NLL. -/
theorem representative_loss_difference (a b c : ℝ)
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    -Real.log (a*c) - (-Real.log (b*c)) = -Real.log a - (-Real.log b) := by
  rw [Real.log_mul ha.ne' hc.ne', Real.log_mul hb.ne' hc.ne']
  abel

/-- A shared frozen path attenuates the entire L1 difference by the
current branch weight. -/
theorem current_read_attenuation {ι : Type*} (s : Finset ι)
    (shared left right : ι → ℝ) (c : ℝ) (hc : 0 ≤ c) :
    (∑ i ∈ s, |(shared i + c * left i) - (shared i + c * right i)|) =
      c * ∑ i ∈ s, |left i - right i| := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have h : (shared i + c * left i) - (shared i + c * right i) =
      c * (left i - right i) := by ring
  rw [h, abs_mul, abs_of_nonneg hc]

end GroupedRead

#print axioms GroupedRead.centered_score_tangent
#print axioms GroupedRead.representative_loss_difference

#print axioms GroupedRead.current_read_attenuation
