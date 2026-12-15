import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
namespace Decision
open Finset
-- Loss difference is replacement minus original. Ties retain the original.
noncomputable def chosen (a b : ℝ) := if a < 0 then b else 0
noncomputable def regret (a b : ℝ) := if (a < 0 ↔ b < 0) then 0 else |b|
theorem exactCost (a b : ℝ) :
    chosen a b = min b 0 + regret a b := by
  by_cases h : b < 0
  · by_cases k : a < 0 <;> simp [chosen,regret,k,h,min_eq_left h.le,abs_of_neg h]
  · have z := le_of_not_gt h
    by_cases k : a < 0 <;> simp [chosen,regret,k,h,min_eq_right z,abs_of_nonneg z]
theorem transfer {ι : Type} (s : Finset ι) (a b : ι → ℝ) :
    min (∑ i ∈ s, b i) 0 - (∑ i ∈ s, chosen (a i) (b i)) =
    (min (∑ i ∈ s, b i) 0 - (∑ i ∈ s, min (b i) 0)) - ∑ i ∈ s, regret (a i) (b i) := by
  simp_rw [exactCost]
  rw [sum_add_distrib]
  ring
theorem bound (a b : ℝ) : regret a b ≤ |a-b| := by
  by_cases h : a < 0 <;> by_cases k : b < 0
  · simp [regret,h,k]
  · rw [abs_of_neg (show a-b < 0 by linarith)]
    simp [regret,h,k,abs_of_nonneg (le_of_not_gt k)]
    linarith
  · rw [abs_of_nonneg (show 0 ≤ a-b by linarith)]
    simp [regret,h,k,abs_of_neg k]
    linarith
  · simp [regret,h,k]
end Decision
#print axioms Decision.exactCost
#print axioms Decision.transfer
#print axioms Decision.bound
