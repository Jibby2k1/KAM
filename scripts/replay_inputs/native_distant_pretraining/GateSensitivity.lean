import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace GateSensitivity

def mass (base memory gate : ℝ) : ℝ := (1-gate)*base + gate*memory

noncomputable def loss (base memory gate : ℝ) : ℝ := -Real.log (mass base memory gate)

/-- With the two predictors held fixed, the gate gradient is relative
to the current mass of the observed outcome. -/
theorem loss_gradient (base memory gate : ℝ) (h : mass base memory gate ≠ 0) :
    HasDerivAt (loss base memory) ((base-memory) / mass base memory gate) gate := by
  have dh : HasDerivAt (mass base memory) (memory-base) gate := by
    unfold mass
    convert (((hasDerivAt_const gate (1:ℝ)).sub (hasDerivAt_id gate)).mul_const base).add
      ((hasDerivAt_id gate).mul_const memory) using 1; ring
  change HasDerivAt (fun x => -Real.log (mass base memory x)) _ gate
  convert (dh.log h).neg using 1
  ring

theorem grad_zero_gate (base memory : ℝ) (hb : base ≠ 0) :
    HasDerivAt (loss base memory) (1-memory/base) 0 := by
  have h : mass base memory 0 ≠ 0 := by simpa [mass] using hb
  convert loss_gradient base memory 0 h using 1
  simp [mass]
  field_simp

/-- The gate's local gradient grows with the gate at fixed component
predictions. The cross-multiplied change is a squared probability contrast. -/
theorem slope_delta (base memory g₁ g₂ : ℝ)
    (h₁ : mass base memory g₁ ≠ 0) (h₂ : mass base memory g₂ ≠ 0) :
    ((base-memory)/mass base memory g₂ - (base-memory)/mass base memory g₁) *
      (mass base memory g₁ * mass base memory g₂) = (g₂-g₁)*(base-memory)^2 := by
  field_simp
  unfold mass
  ring

theorem slope_monotone (base memory g₁ g₂ : ℝ)
    (h₁ : 0 < mass base memory g₁) (h₂ : 0 < mass base memory g₂) (h : g₁ ≤ g₂) :
    (base-memory)/mass base memory g₁ ≤ (base-memory)/mass base memory g₂ := by
  have eqn := slope_delta base memory g₁ g₂ h₁.ne' h₂.ne'
  have right : 0 ≤ (g₂-g₁)*(base-memory)^2 := mul_nonneg (sub_nonneg.mpr h) (sq_nonneg _)
  have left := eqn ▸ right
  have hp : 0 < mass base memory g₁ * mass base memory g₂ := mul_pos h₁ h₂
  have hin : 0 ≤ (base-memory)/mass base memory g₂ - (base-memory)/mass base memory g₁ :=
    nonneg_of_mul_nonneg_left left hp
  exact sub_nonneg.mp hin

end GateSensitivity

#print axioms GateSensitivity.loss_gradient
#print axioms GateSensitivity.grad_zero_gate
#print axioms GateSensitivity.slope_delta
#print axioms GateSensitivity.slope_monotone
