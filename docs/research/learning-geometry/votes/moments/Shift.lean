import Uncertainty

noncomputable section
namespace Gain
open Finset
variable {I : Type} [Fintype I]

/-- Weight drift and conditional-probability drift on a common finite support. -/
theorem shift_radius (v w q r z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (center radius : ℝ) (mass : ∑ i, v i = ∑ i, w i)
    (hr : ∀ i, |(q i - prob (z i)) * h i - center| ≤ radius) :
    |moment v q z h - moment w r z h| ≤
      radius * ∑ i, |v i - w i| + ∑ i, w i * |q i - r i| * |h i| := by
  have hz : ∑ i, (v i - w i) * center = 0 := by
    rw [← sum_mul, sum_sub_distrib, mass, sub_self, zero_mul]
  have he : moment v q z h - moment w r z h =
      ∑ i, ((v i - w i) * ((q i - prob (z i)) * h i - center) +
        w i * (q i - r i) * h i) := by
    conv_lhs => rw [← sub_zero (moment v q z h - moment w r z h), ← hz]
    simp only [moment, ← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    ring
  rw [he, mul_sum, ← sum_add_distrib]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i _
  apply (abs_add_le _ _).trans
  rw [abs_mul, abs_mul (w i * _), abs_mul (w i), abs_of_nonneg (hw i), mul_comm radius]
  exact add_le_add (mul_le_mul_of_nonneg_left (hr i) (abs_nonneg _)) le_rfl

theorem bounded_shift (v w q r z h : I → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hq : ∀ i, 0 ≤ q i ∧ q i ≤ 1) (mass : ∑ i, v i = ∑ i, w i)
    (H : ℝ) (hh : ∀ i, |h i| ≤ H) :
    |moment v q z h - moment w r z h| ≤
      H * ∑ i, |v i - w i| + ∑ i, w i * |q i - r i| * |h i| := by
  apply shift_radius _ _ _ _ _ _ hw 0 H mass
  intro i
  obtain ⟨hl, hu⟩ := hq i
  obtain ⟨hp, hv⟩ := interior (z i)
  have hle : |q i - prob (z i)| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
  rw [sub_zero, abs_mul]
  exact (mul_le_of_le_one_left (abs_nonneg _) hle).trans (hh i)

theorem power_cap (w h : I → ℝ) (hw : ∀ i, 0 ≤ w i) (hm : ∑ i, w i = 1)
    (H : ℝ) (hh : ∀ i, |h i| ≤ H) :
    power w h ≤ H ^ 2 := by
  calc
    _ ≤ ∑ i, w i * H ^ 2 := by
      apply sum_le_sum
      intro i _
      have hp := (abs_nonneg _).trans (hh i)
      apply mul_le_mul_of_nonneg_left _ (hw i)
      rw [← sq_abs (h i)]
      exact (sq_le_sq₀ (abs_nonneg _) hp).mpr (hh i)
    _ = _ := by rw [← sum_mul, hm, one_mul]

#print axioms shift_radius
#print axioms bounded_shift
#print axioms power_cap

end Gain
