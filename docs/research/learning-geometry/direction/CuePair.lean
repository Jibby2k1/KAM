import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! Within one ordinary-probability bin, target probabilities are expressed
in units of the common positive native probability. -/
namespace CuePair
noncomputable section

def forecast (h c : ℝ) := (1-h) + h*c
def hit (g : ℝ) := 2*(1-g)/(1-2*g)
variable {g : ℝ}

theorem baseline (hu : g < 1/2) :
    forecast g (hit g) = (1-g)/(1-2*g) := by
  have h : 0 < 1-2*g := by linarith
  unfold forecast hit
  rw [eq_div_iff h.ne', add_mul, mul_assoc, div_mul_cancel₀ _ h.ne']
  ring

theorem common_step (hu : g < 1/2) (h : ℝ) :
    forecast h 0 / forecast g 0 * (forecast h (hit g) / forecast g (hit g)) =
      1 - ((h-g)/(1-g))^2 := by
  have b : 0 < 1-2*g := by linarith
  have c : 0 < 1-g := by linarith
  rw [baseline hu]
  unfold forecast hit
  simp only [mul_zero, add_zero]
  rw [div_div_eq_mul_div, add_mul, mul_assoc h, div_mul_cancel₀ _ b.ne']
  field_simp
  ring

theorem common_cannot_gain (hu : g < 1/2) (h : ℝ) :
    forecast h 0 / forecast g 0 * (forecast h (hit g) / forecast g (hit g)) ≤ 1 := by
  rw [common_step hu]
  exact sub_le_self _ (sq_nonneg _)

theorem split_gains (hl : 0 < g) (hu : g < 1/2) :
    (g^2 + (2*g-g^2) = 2*g) ∧
    (forecast (g^2) 0 / forecast g 0 = 1+g) ∧
    (forecast (2*g-g^2) (hit g) / forecast g (hit g) = 1+g) ∧
    (1 < 1+g) := by
  have b : 0 < 1-2*g := by linarith
  have c : 0 < 1-g := by linarith
  refine ⟨by ring, ?_, ?_, by linarith⟩
  · unfold forecast
    simp only [mul_zero, add_zero]
    field_simp
    ring
  · rw [baseline hu]
    unfold forecast hit
    field_simp
    ring

#print axioms baseline
#print axioms common_step
#print axioms common_cannot_gain
#print axioms split_gains
end
end CuePair
