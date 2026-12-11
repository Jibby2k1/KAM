import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace UnionMass

/-- A normalized short distribution keeps a total mass of 1-rho
    when the novel part of the longer distribution carries rho. -/
theorem unit_mass {ι : Type*} (s : Finset ι) (short novel : ι → ℝ) (rho : ℝ)
    (hs : (∑ i ∈ s, short i) = 1)
    (hn : (∑ i ∈ s, novel i) = rho) :
    (∑ i ∈ s, ((1 - rho) * short i + novel i)) = 1 := by
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, hs, hn]
  ring

/-- Any previously supported token remains supported if the novel
    redistribution reserves strictly less than all of the mass. -/
theorem retained_positive (s n rho : ℝ) (hs : 0 < s) (hn : 0 ≤ n)
    (hrho : rho < 1) : 0 < (1 - rho) * s + n := by
  exact add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr hrho) hs) hn

/-- When two rows are already on the short support, scaling by the same
    positive constant preserves their ratio. -/
theorem shared_ratio (s t rho : ℝ) (ht : t ≠ 0) (hrho : rho < 1) :
    ((1 - rho) * s) / ((1 - rho) * t) = s / t := by
  have factor : 1-rho ≠ 0 := (sub_pos.mpr hrho).ne'
  field_simp [factor, ht]

end UnionMass

#print axioms UnionMass.unit_mass
#print axioms UnionMass.retained_positive
#print axioms UnionMass.shared_ratio
