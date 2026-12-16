import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring
open Real
namespace Displacement
-- A translation-invariant transition matrix has just one row of free offsets.
theorem reduction {G : Type*} [AddCommGroup G] (q : G → G → ℝ)
    (h : ∀ i j g, q (i+g) (j+g) = q i j) (i j : G) :
    q i j = q 0 (j-i) := by
  simpa [sub_eq_add_neg] using (h i j (-i)).symm
-- For one displacement column, w is joint mass, px is source mass,
-- r is the conditional probability and d is marginal displacement mass.
theorem column {I : Type*} [Fintype I] (w px r : I → ℝ) (d : ℝ)
    (hp : ∀ i, 0 < px i) (hd : 0 < d) (hw : ∀ i, w i = px i * r i) :
    (∑ i, w i * (-log d)) - (∑ i, w i * (-log (r i))) =
      ∑ i, w i * log (w i / (px i * d)) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases h : r i = 0
  · simp [hw i,h]
  · have p := (hp i).ne'
    rw [hw i, mul_div_mul_left _ _ p, log_div h hd.ne']
    ring
#print axioms reduction
#print axioms column
end Displacement
