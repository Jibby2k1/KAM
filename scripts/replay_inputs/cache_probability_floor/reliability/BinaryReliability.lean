import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

namespace BinaryReliability

noncomputable def crossEntropy (p r : ℝ) :=
  -(p * Real.log r + (1-p) * Real.log (1-r))

private theorem weighted_log_bound (p r : ℝ) (hp : 0 < p) (hr : 0 < r) :
    p * (Real.log r - Real.log p) ≤ r-p := by
  have h := Real.log_le_sub_one_of_pos (div_pos hr hp)
  rw [Real.log_div hr.ne' hp.ne'] at h
  calc
    p * (Real.log r - Real.log p) ≤ p * (r/p-1) := mul_le_mul_of_nonneg_left h hp.le
    _ = r-p := by field_simp [hp.ne']

/-- With two relevant outcomes of fixed total mass, the optimal normalized
share matches the conditional target law. -/
theorem optimum (p r : ℝ) (hp : 0 < p) (hp' : p < 1)
    (hr : 0 < r) (hr' : r < 1) :
    crossEntropy p p ≤ crossEntropy p r := by
  unfold crossEntropy
  have a := weighted_log_bound p r hp hr
  have b := weighted_log_bound (1-p) (1-r) (sub_pos.mpr hp') (sub_pos.mpr hr')
  linarith [show p * (Real.log r - Real.log p) +
      (1-p) * (Real.log (1-r) - Real.log (1-p)) ≤ 0 by linarith]

/-- If a distinct signal permits a different conditional target law, using a
share tuned to the old law has strictly larger conditional loss. -/
theorem unique_optimum (p r : ℝ) (hp : 0 < p) (hp' : p < 1)
    (hr : 0 < r) (hr' : r < 1) (h : r ≠ p) :
    crossEntropy p p < crossEntropy p r := by
  have hratio : r/p ≠ 1 := by
    intro he
    exact h ((div_eq_iff hp.ne').mp he |>.trans (one_mul p))
  have a := Real.log_lt_sub_one_of_pos (div_pos hr hp) hratio
  rw [Real.log_div hr.ne' hp.ne'] at a
  have c := calc
    p * (Real.log r - Real.log p) < p * (r/p-1) := mul_lt_mul_of_pos_left a hp
    _ = r-p := by field_simp [hp.ne']
  have d := weighted_log_bound (1-p) (1-r) (sub_pos.mpr hp') (sub_pos.mpr hr')
  unfold crossEntropy
  linarith [show p * (Real.log r - Real.log p) +
      (1-p) * (Real.log (1-r) - Real.log (1-p)) < 0 by linarith]

/-- Without a regime signal, any one share has strictly larger risk than
using the two calibrated shares when both regimes occur and disagree. -/
theorem hidden_regime_gap (u p₀ p₁ r : ℝ) (hu : 0 < u) (hu' : u < 1)
    (h₀ : 0 < p₀) (h₀' : p₀ < 1) (h₁ : 0 < p₁) (h₁' : p₁ < 1)
    (hr : 0 < r) (hr' : r < 1) (hd : p₀ ≠ p₁) :
    u * crossEntropy p₀ p₀ + (1-u) * crossEntropy p₁ p₁ <
      u * crossEntropy p₀ r + (1-u) * crossEntropy p₁ r := by
  by_cases h : r = p₀
  · have hn : r ≠ p₁ := h.symm ▸ hd
    exact add_lt_add_of_le_of_lt
      (mul_le_mul_of_nonneg_left (optimum p₀ r h₀ h₀' hr hr') hu.le)
      (mul_lt_mul_of_pos_left (unique_optimum p₁ r h₁ h₁' hr hr' hn) (sub_pos.mpr hu'))
  · exact add_lt_add_of_lt_of_le
      (mul_lt_mul_of_pos_left (unique_optimum p₀ r h₀ h₀' hr hr' h) hu)
      (mul_le_mul_of_nonneg_left (optimum p₁ r h₁ h₁' hr hr') (sub_nonneg.mpr hu'.le))

end BinaryReliability

#print axioms BinaryReliability.optimum
#print axioms BinaryReliability.unique_optimum
#print axioms BinaryReliability.hidden_regime_gap
