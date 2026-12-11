import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CandidateTilt

variable {I : Type*} [DecidableEq I]

noncomputable def denominator (support : Finset I) (p w : I → ℝ) : ℝ :=
  ∑ i ∈ support, p i * w i

/-- The multipliers change relative probabilities only on the original support. -/
noncomputable def tilt (support : Finset I) (p w : I → ℝ) (i : I) : ℝ :=
  if i ∈ support then
    ((∑ j ∈ support, p j) / denominator support p w) * (p i * w i)
  else p i

theorem unchanged_outside (support : Finset I) (p w : I → ℝ) (i : I)
    (h : i ∉ support) : tilt support p w i = p i := by
  simp [tilt, h]

theorem fixed_mass (support : Finset I) (p w : I → ℝ)
    (h : denominator support p w ≠ 0) :
    (∑ i ∈ support, tilt support p w i) = ∑ i ∈ support, p i := by
  have inside :
      (∑ i ∈ support, tilt support p w i) =
        ∑ i ∈ support, ((∑ j ∈ support, p j) / denominator support p w) * (p i * w i) := by
    apply Finset.sum_congr rfl
    intro i hi
    simp [tilt, hi]
  rw [inside, ← Finset.mul_sum]
  change ((∑ j ∈ support, p j) / denominator support p w) * denominator support p w = _
  exact div_mul_cancel₀ _ h

theorem unit_multiplier (support : Finset I) (p : I → ℝ)
    (h : (∑ j ∈ support, p j) ≠ 0) (i : I) :
    tilt support p (fun _ => 1) i = p i := by
  by_cases hi : i ∈ support
  · simp [tilt, denominator, hi, h]
  · exact unchanged_outside support p (fun _ => 1) i hi

/-- Ratio changes within support depend only on the two multipliers, cross-multiplied. -/
theorem pair_geometry (support : Finset I) (p w : I → ℝ) (i j : I)
    (hi : i ∈ support) (hj : j ∈ support) :
    tilt support p w i * (p j * w j) =
      tilt support p w j * (p i * w i) := by
  simp only [tilt, if_pos hi, if_pos hj]
  ring

#print axioms unchanged_outside
#print axioms fixed_mass
#print axioms unit_multiplier
#print axioms pair_geometry

end CandidateTilt
