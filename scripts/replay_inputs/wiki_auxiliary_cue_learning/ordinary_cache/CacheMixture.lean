import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CacheMixture

noncomputable def mix (p q w : ℝ) : ℝ := (1 - w) * p + w * q

theorem mix_pos {p q w : ℝ} (hp : 0 < p) (hq : 0 ≤ q)
    (hw : 0 ≤ w) (hw' : w < 1) : 0 < mix p q w := by
  unfold mix
  exact add_pos_of_pos_of_nonneg
    (mul_pos (sub_pos.mpr hw') hp) (mul_nonneg hw hq)

/-- A mixture incurs at most the log cost of reserving mass for the cache. -/
theorem excess_le_reserve {p q w : ℝ} (hp : 0 < p) (hq : 0 ≤ q)
    (hw : 0 ≤ w) (hw' : w < 1) :
    Real.log p - Real.log (mix p q w) ≤ -Real.log (1 - w) := by
  have h := sub_pos.mpr hw'
  have lb : (1 - w) * p ≤ mix p q w := by
    unfold mix
    exact le_add_of_nonneg_right (mul_nonneg hw hq)
  have logOrder := Real.log_le_log (mul_pos h hp) lb
  rw [Real.log_mul (ne_of_gt h) (ne_of_gt hp)] at logOrder
  linarith

/-- Supporting affine lower bound on the observed log-loss change at weight zero. -/
theorem excess_ge_tangent {p q w : ℝ} (hp : 0 < p) (hq : 0 ≤ q)
    (hw : 0 ≤ w) (hw' : w < 1) :
    w * (1 - q / p) ≤ Real.log p - Real.log (mix p q w) := by
  have hm := mix_pos hp hq hw hw'
  have bound := Real.log_le_sub_one_of_pos (div_pos hm hp)
  rw [Real.log_div (ne_of_gt hm) (ne_of_gt hp)] at bound
  have ratio : mix p q w / p - 1 = -(w * (1 - q / p)) := by
    unfold mix
    field_simp [ne_of_gt hp]
    ring
  rw [ratio] at bound
  linarith

/-- If on this law the weighted cache-to-base probability ratio is at most one
    on average, any single nonnegative cache weight below one has nonnegative excess risk. -/
theorem no_global_gain_of_ratio_le_one {I : Type} [Fintype I] (p q alpha : I → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 ≤ q i) (ha : ∀ i, 0 ≤ alpha i)
    {w : ℝ} (hw : 0 ≤ w) (hw' : w < 1)
    (ratio : ∑ i, alpha i * (q i / p i) ≤ ∑ i, alpha i) :
    0 ≤ ∑ i, alpha i * (Real.log (p i) - Real.log (mix (p i) (q i) w)) := by
  have sumBound := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
    mul_le_mul_of_nonneg_left (excess_ge_tangent (hp i) (hq i) hw hw') (ha i))
  have split :
      (∑ i, alpha i * (w * (1 - q i / p i))) =
        w * ((∑ i, alpha i) - ∑ i, alpha i * (q i / p i)) := by
    rw [mul_sub, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [split] at sumBound
  exact le_trans (mul_nonneg hw (sub_nonneg.mpr ratio)) sumBound

end CacheMixture

#print axioms CacheMixture.mix_pos
#print axioms CacheMixture.excess_le_reserve
#print axioms CacheMixture.excess_ge_tangent
#print axioms CacheMixture.no_global_gain_of_ratio_le_one
