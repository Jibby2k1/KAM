import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace NormalizedAddressGeometry

noncomputable def squaredCosineXAxis (x y : ℝ) : ℝ := x ^ 2 / (x ^ 2 + y ^ 2)

noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

/-- Linear normalized dot attention ties all positive scalings of
    the key (1, -1) when the query points along the positive x-axis. -/
theorem ray_tie (a : ℝ) (ha : 0 < a) :
    squaredCosineXAxis a (-a) = 1 / 2 := by
  unfold squaredCosineXAxis
  have h : a ^ 2 + (-a) ^ 2 ≠ 0 := by positivity
  field_simp
  ring

theorem silu_pos {a : ℝ} (h : 0 < a) : 0 < silu a := by
  unfold silu
  positivity

theorem silu_negative_coordinate (a : ℝ) :
    silu (-a) = -(Real.exp (-a) * silu a) := by
  unfold silu
  rw [neg_neg, Real.exp_neg]
  have hp : 0 < Real.exp a := Real.exp_pos a
  have hp1 : 1 + Real.exp a ≠ 0 := by positivity
  have hp2 : 1 + (Real.exp a)⁻¹ ≠ 0 := by positivity
  field_simp [hp.ne', hp1, hp2]
  ring

theorem silu_cosine_formula (a : ℝ) (ha : 0 < a) :
    squaredCosineXAxis (silu a) (silu (-a)) = 1 / (1 + (Real.exp (-a)) ^ 2) := by
  rw [silu_negative_coordinate]
  unfold squaredCosineXAxis
  have kp : 0 < silu a := silu_pos ha
  have h : silu a ^ 2 + (-(Real.exp (-a) * silu a)) ^ 2 ≠ 0 := by positivity
  have h2 : 1 + Real.exp (-a) ^ 2 ≠ 0 := by positivity
  field_simp [h, h2]

/-- SiLU before normalization resolves the linear ray tie.
    Both scores are positive, so ordering their squares orders the cosines. -/
theorem silu_breaks_ray_tie (a b : ℝ) (ha : 0 < a) (hab : a < b) :
    squaredCosineXAxis (silu a) (silu (-a)) <
      squaredCosineXAxis (silu b) (silu (-b)) := by
  have hb : 0 < b := lt_trans ha hab
  rw [silu_cosine_formula a ha, silu_cosine_formula b hb]
  have h : Real.exp (-b) < Real.exp (-a) := Real.exp_lt_exp.mpr (by linarith)
  have hpos : 0 < Real.exp (-b) := Real.exp_pos _
  apply one_div_lt_one_div_of_lt (by positivity)
  nlinarith

end NormalizedAddressGeometry

#print axioms NormalizedAddressGeometry.ray_tie
#print axioms NormalizedAddressGeometry.silu_cosine_formula
#print axioms NormalizedAddressGeometry.silu_breaks_ray_tie
