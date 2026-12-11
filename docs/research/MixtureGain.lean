import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace MixtureGain

/-- Holding the memory mass fixed preserves the direction of a
    pointwise native gain while shrinking its log magnitude. -/
theorem improvement_attenuation (a m p q : ℝ)
    (ha : 0 < a) (hm : 0 ≤ m) (hp : 0 < p) (hpq : p ≤ q) :
    0 ≤ Real.log ((a * q + m) / (a * p + m)) ∧
      Real.log ((a * q + m) / (a * p + m)) ≤ Real.log (q / p) := by
  have hbase := add_pos_of_pos_of_nonneg (mul_pos ha hp) hm
  have hnew := add_pos_of_pos_of_nonneg (mul_pos ha (hp.trans_le hpq)) hm
  have horder := add_le_add_right (mul_le_mul_of_nonneg_left hpq ha.le) m
  constructor
  · exact Real.log_nonneg ((one_le_div hbase).2 horder)
  · apply Real.log_le_log (div_pos hnew hbase)
    apply (div_le_div_iff₀ hbase hp).2
    calc
      (a * q + m) * p = a * p * q + m * p := by ring
      _ ≤ a * p * q + m * q := add_le_add_left (mul_le_mul_of_nonneg_left hpq hm) _
      _ = q * (a * p + m) := by ring

/-- Two legal binary contexts can improve in aggregate in the native
    decoder and worsen with the same context-specific memory masses. -/
theorem two_context_reversal :
    0 < Real.log ((1 / 5 : ℝ) / (1 / 10)) + Real.log ((1 / 2 : ℝ) / (4 / 5)) ∧
      Real.log (((4 / 5 : ℝ) * (1 / 5) + 1 / 5) / ((4 / 5) * (1 / 10) + 1 / 5)) +
      Real.log (((4 / 5 : ℝ) * (1 / 2)) / ((4 / 5) * (4 / 5))) < 0 := by
  constructor
  · rw [← Real.log_mul (by norm_num) (by norm_num)]
    exact Real.log_pos (by norm_num)
  · rw [← Real.log_mul (by norm_num) (by norm_num)]
    exact Real.log_neg (by norm_num) (by norm_num)

end MixtureGain

#print axioms MixtureGain.improvement_attenuation
#print axioms MixtureGain.two_context_reversal
