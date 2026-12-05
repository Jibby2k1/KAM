import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace SignedProtection

noncomputable def disturbance (p m : ℝ) : ℝ := (|p| + |m|) / 2

noncomputable def evenChange (p m : ℝ) : ℝ := (p + m) / 2

noncomputable def oddChange (p m : ℝ) : ℝ := (p - m) / 2

/-- Absolute disturbance is the larger of the even and odd response channels. -/
theorem disturbance_eq_max_channels (p m : ℝ) :
    disturbance p m = max |evenChange p m| |oddChange p m| := by
  unfold disturbance evenChange oddChange
  have denom : 0 < (2 : ℝ) := by norm_num
  rw [abs_div, abs_div, abs_of_pos denom]
  have absMinus : |p - m| ≤ |p| + |m| := by
    simpa [sub_eq_add_neg] using abs_add_le p (-m)
  apply le_antisymm
  · by_cases hp : 0 ≤ p
    · by_cases hm : 0 ≤ m
      · apply le_trans _ (le_max_left _ _)
        rw [abs_of_nonneg hp, abs_of_nonneg hm, abs_of_nonneg (add_nonneg hp hm)]
      · apply le_trans _ (le_max_right _ _)
        rw [abs_of_nonneg hp, abs_of_nonpos (le_of_not_ge hm),
            abs_of_nonneg (by linarith only [hp, hm] : 0 ≤ p - m)]
        linarith
    · by_cases hm : 0 ≤ m
      · apply le_trans _ (le_max_right _ _)
        rw [abs_of_nonpos (le_of_not_ge hp), abs_of_nonneg hm,
            abs_of_nonpos (by linarith only [hp, hm] : p - m ≤ 0)]
        linarith
      · apply le_trans _ (le_max_left _ _)
        rw [abs_of_nonpos (le_of_not_ge hp), abs_of_nonpos (le_of_not_ge hm),
            abs_of_nonpos (add_nonpos (le_of_not_ge hp) (le_of_not_ge hm))]
        linarith
  · exact max_le (div_le_div_of_nonneg_right (abs_add_le p m) denom.le)
      (div_le_div_of_nonneg_right absMinus denom.le)

/-- The first-order disturbance error cannot exceed the average two-sign remainder. -/
theorem disturbance_change_bound (p m linearP linearM : ℝ) :
    |disturbance p m - disturbance linearP linearM| ≤ disturbance (p - linearP) (m - linearM) := by
  have hp := abs_sub_abs_le_abs_sub p linearP
  have hm := abs_sub_abs_le_abs_sub m linearM
  have hp' : |linearP| - |p| ≤ |p - linearP| := by
    rw [abs_sub_comm]
    exact abs_sub_abs_le_abs_sub linearP p
  have hm' : |linearM| - |m| ≤ |m - linearM| := by
    rw [abs_sub_comm]
    exact abs_sub_abs_le_abs_sub linearM m
  unfold disturbance
  exact abs_le.mpr ⟨by linarith only [hp', hm'], by linarith only [hp, hm]⟩

/-- A sufficiently separated first-order disturbance comparison determines the finite ordering. -/
theorem finite_order_certificate (protectedP protectedM shamP shamM protLinP protLinM shamLinP shamLinM : ℝ)
    (margin : disturbance protLinP protLinM + disturbance (protectedP-protLinP) (protectedM-protLinM)
              + disturbance (shamP-shamLinP) (shamM-shamLinM) < disturbance shamLinP shamLinM) :
    disturbance protectedP protectedM < disturbance shamP shamM := by
  have prot := (abs_le.mp (disturbance_change_bound protectedP protectedM protLinP protLinM)).2
  have sham := (abs_le.mp (disturbance_change_bound shamP shamM shamLinP shamLinM)).1
  linarith only [prot, sham, margin]

end SignedProtection

#print axioms SignedProtection.disturbance_eq_max_channels
#print axioms SignedProtection.disturbance_change_bound
#print axioms SignedProtection.finite_order_certificate
