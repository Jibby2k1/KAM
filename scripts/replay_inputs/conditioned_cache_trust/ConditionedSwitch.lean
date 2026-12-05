import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace ConditionedSwitch

theorem positive_kernel (r d : ℝ) (hr : 0 < r) (hr' : r < 1) (hd : 0 < d)
    (hd' : d < 1) :
    0 < r*d ∧ 0 < r*(1-d) ∧ 0 < 1-r*d ∧ 0 < 1-r*(1-d) ∧
    0 < (1-r*d)*(1-r*(1-d)) - (r*d)*(r*(1-d)) := by
  have hnd : 0 < 1-d := by linarith
  have h₁ : r*d < r := by nlinarith [mul_pos hr hnd]
  have h₂ : r*(1-d) < r := by nlinarith [mul_pos hr hd]
  refine ⟨mul_pos hr hd, mul_pos hr hnd, by linarith, by linarith, ?_⟩
  have hid : (1-r*d)*(1-r*(1-d)) - (r*d)*(r*(1-d)) = 1-r := by ring
  rw [hid]
  linarith

theorem ab_floor (r d : ℝ) (hr : (0.02:ℝ) ≤ r)
    (hd : (0.02:ℝ) ≤ d) (hd' : d ≤ (0.98:ℝ)) :
    (0.0028:ℝ)^2 ≤ (r*d)*(r*(1-d)) := by
  have hd1 : 0 ≤ d - 0.02 := by linarith
  have hd2 : 0 ≤ 0.98 - d := by linarith
  have hprod : (0.0196:ℝ) ≤ d*(1-d) := by nlinarith [mul_nonneg hd1 hd2]
  have hs : (0.02:ℝ)^2 ≤ r^2 := by nlinarith [mul_nonneg (sub_nonneg.mpr hr) (show 0 ≤ r+0.02 by linarith)]
  calc
    (0.0028:ℝ)^2 = (0.02:ℝ)^2 * 0.0196 := by norm_num
    _ ≤ r^2 * (d*(1-d)) := mul_le_mul hs hprod (by norm_num) (sq_nonneg r)
    _ = (r*d)*(r*(1-d)) := by ring

theorem contraction_ceiling (A B : ℝ) (hA : 0 ≤ A) (hA' : A ≤ 1)
    (hB : (0.0028:ℝ) ≤ B) :
    (A-B)/(A+B) ≤ (1-(0.0028:ℝ))/(1+(0.0028:ℝ)) := by
  have hden : 0 < A+B := by linarith
  have hfixed : 0 < 1+(0.0028:ℝ) := by norm_num
  apply (div_le_div_iff₀ hden hfixed).2
  linarith

theorem identical_emissions (p c : ℝ) : (1-p)*c + p*c = c := by ring

theorem affine_common_evidence (gain offset evidence lo hi : ℝ) :
    (offset + gain*(hi+evidence)) - (offset + gain*(lo+evidence)) = gain*(hi-lo) := by
  ring

theorem affine_box_term (x w : ℝ) (hx : 0 ≤ x) (hx' : x ≤ 1) :
    w*x ≤ max 0 w := by
  by_cases hw : 0 ≤ w
  · have h : w*x ≤ w*1 := mul_le_mul_of_nonneg_left hx' hw
    exact le_trans (by simpa using h) (le_max_right 0 w)
  · have h : w*x ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge hw) hx
    exact le_trans h (le_max_left 0 w)

end ConditionedSwitch

#print axioms ConditionedSwitch.positive_kernel
#print axioms ConditionedSwitch.ab_floor
#print axioms ConditionedSwitch.contraction_ceiling
#print axioms ConditionedSwitch.identical_emissions
#print axioms ConditionedSwitch.affine_common_evidence
#print axioms ConditionedSwitch.affine_box_term
