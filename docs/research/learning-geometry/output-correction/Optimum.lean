import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace ByteOptimum
open Finset
variable {ι : Type} [Fintype ι]

theorem weighted_log (a b p r z : ℝ) :
    -(a*p)*Real.log z - b*r*Real.log z = -(a*p+b*r)*Real.log z := by ring

theorem tangent (p z : ℝ) (hp : 0 < p) (hz : 0 < z) :
    p * (Real.log z - Real.log p) ≤ z - p := by
  rw [← Real.log_div hz.ne' hp.ne']
  have h := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (div_pos hz hp)) hp.le
  calc
    _ ≤ _ := h
    _ = _ := by rw [mul_sub, mul_div_cancel₀ _ hp.ne', mul_one]

theorem minimum (a b : ℝ) (p r m z : ι → ℝ)
    (mass : ∀ i, a*p i + b*r i = (a+b)*m i)
    (scale : 0 ≤ a+b) (hp : ∀ i, 0 < m i) (hz : ∀ i, 0 < z i)
    (hm : ∑ i, m i = 1) (hs : ∑ i, z i = 1) :
    ∑ i, (-(a*p i)*Real.log (m i) - b*r i*Real.log (m i)) ≤
    ∑ i, (-(a*p i)*Real.log (z i) - b*r i*Real.log (z i)) := by
  have h : ∑ i, ((-(a*p i)*Real.log (m i) - b*r i*Real.log (m i)) -
      (-(a*p i)*Real.log (z i) - b*r i*Real.log (z i))) ≤
      ∑ i, (a+b)*(z i-m i) := by
    apply sum_le_sum
    intro i _
    rw [weighted_log, weighted_log, mass]
    have u := mul_le_mul_of_nonneg_left (tangent _ _ (hp i) (hz i)) scale
    linarith
  have hzm : ∑ i, (z i - m i) = 0 := by rw [sum_sub_distrib, hs, hm, sub_self]
  rw [sum_sub_distrib, ← mul_sum, hzm, mul_zero] at h
  exact sub_nonpos.mp h

theorem preserve (u v p m : ℝ) (hp : p ≠ 0) (hm : m ≠ 0) :
    (u * (m/p))/m = u/p ∧ (v * (m/p))/m = v/p := by
  constructor <;> field_simp

end ByteOptimum
#print axioms ByteOptimum.weighted_log
#print axioms ByteOptimum.tangent
#print axioms ByteOptimum.minimum
#print axioms ByteOptimum.preserve
