import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Ring

namespace KAM.ReadoutProjection

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem residual_is_readout_orthogonal (u x : E) (unit : ‖u‖ = 1) :
    inner ℝ u (x - inner ℝ u x • u) = 0 := by
  rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, unit]
  ring

theorem readout_energy_partition (u x : E) (unit : ‖u‖ = 1) :
    ‖x‖ ^ 2 = (inner ℝ u x) ^ 2 + ‖x - inner ℝ u x • u‖ ^ 2 := by
  rw [norm_sub_sq_real, norm_smul, unit, mul_one, Real.norm_eq_abs, sq_abs,
    real_inner_smul_right, real_inner_comm x u]
  ring

/-- An orthogonal write leaves the unnormalized answer numerator invariant. -/
theorem residual_keeps_numerator (u state x : E) (unit : ‖u‖ = 1) :
    inner ℝ u (state + (x - inner ℝ u x • u)) = inner ℝ u state := by
  rw [inner_add_right, residual_is_readout_orthogonal u x unit, add_zero]

#print axioms residual_is_readout_orthogonal
#print axioms readout_energy_partition
#print axioms residual_keeps_numerator

end KAM.ReadoutProjection
