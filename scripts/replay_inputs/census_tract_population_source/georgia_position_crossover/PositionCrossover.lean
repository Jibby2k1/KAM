import Mathlib.Data.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

namespace KAM.GeorgiaPositionCrossover

/-- The within-county contrast used in the crossover protocol. -/
noncomputable def contrast (first second third fourth : ℝ) : ℝ :=
  first - (second + third + fourth) / 3

theorem county_offset_cancels (a b c d county : ℝ) :
    contrast (a + county) (b + county) (c + county) (d + county)
      = contrast a b c d := by
  unfold contrast
  ring

theorem first_is_less_negative (a b c d : ℝ)
    (h₁ : b < a) (h₂ : c < a) (h₃ : d < a) :
    0 < contrast a b c d := by
  unfold contrast
  linarith

/-- In a cyclic four-row design, any original row reaches any requested
position for exactly one shift. -/
theorem one_shift_per_position (original target : Fin 4) :
    ∃! shift : Fin 4, original + shift = target := by
  refine ⟨target - original, ?_, ?_⟩
  · fin_cases original <;> fin_cases target <;> decide
  · intro shift h
    fin_cases original <;> fin_cases target <;> fin_cases shift <;> revert h <;> decide

/-- Between-county measurements can exaggerate attenuation even when the
within-county position effect is identical and negative in both counties. -/
theorem cohort_comparison_can_reverse :
    let countyA : Fin 4 → ℝ := fun r => if r = 0 then 3 else 4
    let countyB : Fin 4 → ℝ := fun r => if r = 0 then -1 else 0
    0 < countyA 0 - countyB 1 ∧
      contrast (countyA 0) (countyA 1) (countyA 2) (countyA 3) < 0 ∧
      contrast (countyB 0) (countyB 1) (countyB 2) (countyB 3) < 0 := by
  have two : (2 : Fin 4) ≠ 0 := by decide
  have three : (3 : Fin 4) ≠ 0 := by decide
  norm_num [contrast, two, three]

end KAM.GeorgiaPositionCrossover

#print axioms KAM.GeorgiaPositionCrossover.county_offset_cancels
#print axioms KAM.GeorgiaPositionCrossover.first_is_less_negative
#print axioms KAM.GeorgiaPositionCrossover.one_shift_per_position
#print axioms KAM.GeorgiaPositionCrossover.cohort_comparison_can_reverse
