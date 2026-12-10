import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.ReadoutReference

/-- A branch's own probability law always gives that branch a
nonnegative expected log-score advantage over another branch. -/
theorem own_reference_favors_self {ι : Type*} [Fintype ι] (p q : ι → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (p_sum : ∑ i, p i = 1) (q_sum : ∑ i, q i = 1) :
    0 ≤ ∑ i, p i * (Real.log (p i) - Real.log (q i)) := by
  have point (i : ι) : p i - q i ≤ p i * (Real.log (p i) - Real.log (q i)) := by
    have h := Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))
    rw [Real.log_div (ne_of_gt (hq i)) (ne_of_gt (hp i))] at h
    have mul_h := mul_le_mul_of_nonneg_left h (le_of_lt (hp i))
    have algebra : p i * (q i / p i - 1) = q i - p i := by field_simp [ne_of_gt (hp i)]
    rw [algebra] at mul_h
    nlinarith only [mul_h]
  have bound := Finset.sum_le_sum (s := Finset.univ) (fun i _ => point i)
  simpa [Finset.sum_sub_distrib, p_sum, q_sum] using bound

/-- On an affine directional response, quarter and three-quarter
doses recover the full endpoint displacement, after scaling. -/
theorem midpoint_dose_affine (base delta : ℝ) :
    2 * ((base + delta / 4) - (base + 3 * delta / 4)) = base - (base + delta) := by
  ring

end KAM.ReadoutReference

#print axioms KAM.ReadoutReference.own_reference_favors_self
#print axioms KAM.ReadoutReference.midpoint_dose_affine
