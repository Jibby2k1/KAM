import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace SparseOutputKL

noncomputable def term (p q : ℝ) : ℝ := p * Real.log (p / q)

/-- Where the fixed mixture share multiplies both distributions and
    there is no copy mass in either, the log ratio is unchanged. -/
theorem weighted_on_miss (a p q : ℝ) (ha : a ≠ 0) (hq : q ≠ 0) :
    term (a * p) (a * q) = a * term p q := by
  have cancel : (a * p) / (a * q) = p / q := by
    field_simp [ha, hq]
  rw [term, cancel, term]
  ring

/-- The exact deployed KL consists of the native KL scaled by the
    fixed mixture share, plus changes on the copy support union. The
    copy entries are already scaled by the memory's mixture share. -/
theorem supported_correction {ι : Type*} [Fintype ι] [DecidableEq ι]
    (a : ℝ) (p q m n : ι → ℝ) (support : Finset ι)
    (ha : a ≠ 0) (hq : ∀ i, q i ≠ 0)
    (outside : ∀ i ∉ support, m i = 0 ∧ n i = 0) :
    (∑ i, term (a * p i + m i) (a * q i + n i)) =
      a * (∑ i, term (p i) (q i)) +
        ∑ i ∈ support, (term (a * p i + m i) (a * q i + n i) -
          a * term (p i) (q i)) := by
  have hsum :
      (∑ i ∈ support, (term (a * p i + m i) (a * q i + n i) -
        a * term (p i) (q i))) =
      ∑ i, (term (a * p i + m i) (a * q i + n i) -
        a * term (p i) (q i)) := by
    apply Finset.sum_subset (Finset.subset_univ support)
    intro i _ hi
    obtain ⟨hm, hn⟩ := outside i hi
    simp [hm, hn, weighted_on_miss a (p i) (q i) ha (hq i)]
  rw [hsum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

end SparseOutputKL

#print axioms SparseOutputKL.weighted_on_miss
#print axioms SparseOutputKL.supported_correction
