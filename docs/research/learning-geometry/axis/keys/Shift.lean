import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open Finset Real
noncomputable section
namespace KeyShift
variable {I : Type*} [DecidableEq I]

def shift (z : I → ℝ) (c : ℝ) := fun i => z i + c
def normalizer (s : Finset I) (z : I → ℝ) := ∑ i ∈ s, Real.exp (z i)
def prob (s : Finset I) (z : I → ℝ) (i : I) :=
  if i ∈ s then Real.exp (z i) / normalizer s z else 0
def moment (s : Finset I) (z x : I → ℝ) := ∑ i ∈ s, prob s z i * x i
def centered (s : Finset I) (z : I → ℝ) (i : I) := z i - moment s z z

omit [DecidableEq I] in
theorem normalizer_pos (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) :
    0 < normalizer s z :=
  sum_pos (fun _ _ => Real.exp_pos _) hs

theorem allowed (s : Finset I) (z : I → ℝ) (i : I) (hi : i ∈ s) :
    0 < prob s z i := by
  rw [prob, if_pos hi]
  exact div_pos (Real.exp_pos _) (normalizer_pos s ⟨i, hi⟩ z)

theorem masked (s : Finset I) (z : I → ℝ) (i : I) (hi : i ∉ s) :
    prob s z i = 0 := if_neg hi

theorem sum_prob (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) :
    ∑ i ∈ s, prob s z i = 1 := by
  calc
    _ = ∑ i ∈ s, Real.exp (z i) * (normalizer s z)⁻¹ := by
      apply sum_congr rfl
      intro i hi
      rw [prob, if_pos hi, div_eq_mul_inv]
    _ = 1 := by
      rw [← sum_mul]
      exact mul_inv_cancel₀ (normalizer_pos s hs z).ne'

omit [DecidableEq I] in
theorem shift_mass (s : Finset I) (z : I → ℝ) (c : ℝ) :
    normalizer s (shift z c) = normalizer s z * Real.exp c := by
  simp only [normalizer, shift, Real.exp_add, sum_mul]

theorem shift_prob (s : Finset I) (z : I → ℝ) (c : ℝ) :
    prob s (shift z c) = prob s z := by
  funext i
  by_cases hi : i ∈ s
  · rw [prob, prob, if_pos hi, if_pos hi, shift_mass]
    simp only [shift, Real.exp_add]
    exact mul_div_mul_right _ _ (Real.exp_pos c).ne'
  · rw [masked s _ i hi, masked s _ i hi]

theorem shift_moment (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c : ℝ) :
    moment s (shift z c) (shift z c) = moment s z z + c := by
  unfold moment
  rw [shift_prob]
  simp only [shift, mul_add, sum_add_distrib, ← sum_mul, sum_prob s hs, one_mul]

theorem shift_centered (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c : ℝ) :
    centered s (shift z c) = centered s z := by
  funext i
  rw [centered, centered, shift_moment s hs]
  unfold shift
  ring

def variance (s : Finset I) (z : I → ℝ) :=
  moment s z (fun i => (centered s z i)^2)
def positive (s : Finset I) (z : I → ℝ) (i : I) := max (centered s z i) 0
def mass_pos (s : Finset I) (z : I → ℝ) :=
  moment s z (fun i => (positive s z i)^2)

/-- In the tested code ε is 1e-20. The real formula also covers the threshold tie. -/
def slope (s : Finset I) (ε : ℝ) (z : I → ℝ) :=
  if ε < variance s z then mass_pos s z / max (variance s z) ε else 0
def residual (s : Finset I) (ε : ℝ) (z : I → ℝ) (i : I) :=
  positive s z i - slope s ε z * centered s z i
def adjusted (s : Finset I) (ε a : ℝ) (z : I → ℝ) (i : I) :=
  z i + a * residual s ε z i
def projected (s : Finset I) (ε a : ℝ) (z : I → ℝ) :=
  prob s (adjusted s ε a z)

theorem shift_variance (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c : ℝ) :
    variance s (shift z c) = variance s z := by
  unfold variance
  rw [shift_centered s hs]
  unfold moment
  rw [shift_prob]

theorem shift_positive (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c : ℝ) :
    positive s (shift z c) = positive s z := by
  funext i
  rw [positive, positive, shift_centered s hs]

theorem shift_slope (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c ε : ℝ) :
    slope s ε (shift z c) = slope s ε z := by
  simp only [slope, shift_variance s hs, mass_pos, moment, shift_prob, shift_positive s hs]

theorem shift_residual (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c ε : ℝ) :
    residual s ε (shift z c) = residual s ε z := by
  funext i
  rw [residual, residual, shift_positive s hs, shift_centered s hs, shift_slope s hs]

theorem adjusted_shift (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c ε a : ℝ) :
    adjusted s ε a (shift z c) = shift (adjusted s ε a z) c := by
  funext i
  unfold adjusted
  rw [shift_residual s hs]
  unfold shift
  ring

theorem projected_shift (s : Finset I) (hs : s.Nonempty) (z : I → ℝ) (c ε a : ℝ) :
    projected s ε a (shift z c) = projected s ε a z := by
  rw [projected, projected, adjusted_shift s hs, shift_prob]

end KeyShift
#print axioms KeyShift.normalizer_pos
#print axioms KeyShift.allowed
#print axioms KeyShift.masked
#print axioms KeyShift.sum_prob
#print axioms KeyShift.shift_mass
#print axioms KeyShift.shift_prob
#print axioms KeyShift.shift_moment
#print axioms KeyShift.shift_centered
#print axioms KeyShift.shift_variance
#print axioms KeyShift.shift_positive
#print axioms KeyShift.shift_slope
#print axioms KeyShift.shift_residual
#print axioms KeyShift.adjusted_shift
#print axioms KeyShift.projected_shift
