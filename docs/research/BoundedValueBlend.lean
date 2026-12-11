import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.BoundedValueBlend

/-- Baseline squared error plus the quadratic change induced by
a fixed mass, one-dimensional value intervention. -/
def loss (normSq alignment baseline dose : ℝ) : ℝ :=
  baseline - 2 * alignment * dose + normSq * dose ^ 2

/-- Completing the square gives the local, unconstrained read optimum. -/
theorem square_gap (a b c y : ℝ) (ha : a ≠ 0) :
    loss a b c y - loss a b c (b/a) = a * (y - b/a)^2 := by
  unfold loss
  field_simp [ha]
  ring

/-- The clipped coefficient minimizes the local squared error over
all admissible convex blends at the same softmax mass. -/
theorem clipped_optimal {a b c y : ℝ} (ha : 0 < a)
    (y0 : 0 ≤ y) (y1 : y ≤ 1) :
    loss a b c (min 1 (max 0 (b/a))) ≤ loss a b c y := by
  by_cases hneg : b ≤ 0
  · have hq : b / a ≤ 0 := div_nonpos_of_nonpos_of_nonneg hneg ha.le
    rw [max_eq_left hq, min_eq_right zero_le_one]
    unfold loss
    have h1 : 0 ≤ a * y ^ 2 := mul_nonneg ha.le (sq_nonneg _)
    have h2 : b*y ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hneg y0
    nlinarith only [h1,h2]
  · have hb : 0 < b := lt_of_not_ge hneg
    rw [max_eq_right (div_nonneg hb.le ha.le)]
    by_cases hlarge : a ≤ b
    · have hq : 1 ≤ b/a := by
        apply (le_div_iff₀ ha).2
        simpa using hlarge
      rw [min_eq_left hq]
      have h1 : 0 ≤ 2*b-a*(1+y) := by
        have hh := mul_le_mul_of_nonneg_left y1 ha.le
        nlinarith only [hh,hlarge]
      have hh : 0 ≤ (1-y)*(2*b-a*(1+y)) := mul_nonneg (sub_nonneg.mpr y1) h1
      have hdiff : loss a b c y - loss a b c 1 = (1-y)*(2*b-a*(1+y)) := by
        unfold loss
        ring
      rw [← hdiff] at hh
      exact sub_nonneg.mp hh
    · have hq : b/a ≤ 1 := by
        apply (div_le_iff₀ ha).2
        simpa using (le_of_lt (lt_of_not_ge hlarge))
      rw [min_eq_right hq]
      have hh : 0 ≤ a*(y-b/a)^2 := mul_nonneg ha.le (sq_nonneg _)
      rw [← square_gap a b c y (ne_of_gt ha)] at hh
      exact sub_nonneg.mp hh

/-- The coefficient cannot increase the diagnosed local squared error
relative to the unedited value. This is not a suffix-loss certificate. -/
theorem no_worse_than_bypass {a b c : ℝ} (ha : 0 < a) :
    loss a b c (min 1 (max 0 (b/a))) ≤ loss a b c 0 :=
  clipped_optimal ha le_rfl zero_le_one

end KAM.BoundedValueBlend

#print axioms KAM.BoundedValueBlend.square_gap
#print axioms KAM.BoundedValueBlend.clipped_optimal
#print axioms KAM.BoundedValueBlend.no_worse_than_bypass
