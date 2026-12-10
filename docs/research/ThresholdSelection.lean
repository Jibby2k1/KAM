import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.ThresholdSelection

/-- A threshold separation certificate makes a selection optimal for
an additive head-score objective at a fixed cardinality. The theorem
fits squared local edit energy, without assuming token loss is additive. -/
theorem maximize_additive {ι : Type*} [DecidableEq ι]
    (selected alternative : Finset ι) (energy : ι → ℝ) (threshold : ℝ)
    (sameSize : selected.card = alternative.card)
    (high : ∀ i ∈ selected, threshold ≤ energy i)
    (low : ∀ i ∈ alternative, i ∉ selected → energy i ≤ threshold) :
    (∑ i ∈ alternative, energy i) ≤ ∑ i ∈ selected, energy i := by
  let intersection := selected ∩ alternative
  let centered := fun i => energy i - threshold
  have aSub : intersection ⊆ alternative := Finset.inter_subset_right
  have sSub : intersection ⊆ selected := Finset.inter_subset_left
  have aSplit : (∑ i ∈ alternative \ intersection, centered i) + (∑ i ∈ intersection, centered i) =
      ∑ i ∈ alternative, centered i := Finset.sum_sdiff aSub
  have sSplit : (∑ i ∈ selected \ intersection, centered i) + (∑ i ∈ intersection, centered i) =
      ∑ i ∈ selected, centered i := Finset.sum_sdiff sSub
  have aNonpos : (∑ i ∈ alternative \ intersection, centered i) ≤ 0 := by
    apply Finset.sum_nonpos
    intro i hi
    obtain ⟨inAlternative, notBoth⟩ := Finset.mem_sdiff.mp hi
    apply sub_nonpos.mpr (low i inAlternative ?_)
    intro inSelected
    exact notBoth (Finset.mem_inter.mpr ⟨inSelected, inAlternative⟩)
  have sNonneg : 0 ≤ ∑ i ∈ selected \ intersection, centered i := by
    apply Finset.sum_nonneg
    intro i hi
    exact sub_nonneg.mpr (high i (Finset.mem_sdiff.mp hi).1)
  have bound : (∑ i ∈ alternative, centered i) ≤ ∑ i ∈ selected, centered i := by
    linarith
  simp only [centered, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, sameSize] at bound
  linarith

end KAM.ThresholdSelection

#print axioms KAM.ThresholdSelection.maximize_additive
