import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace ConditionalSuccessor

variable {I T : Type} [Fintype I] [DecidableEq T]

noncomputable def emission (w : I → ℝ) (a : I → T) (y : T) : ℝ :=
  ∑ i, if a i = y then w i else 0

theorem impossible_emission (w : I → ℝ) (a : I → T) (y : T)
    (h : ∀ i, a i ≠ y) : emission w a y = 0 := by
  simp [emission, h]

theorem singleton_emission (w : I → ℝ) (a : I → T) (y : T)
    (h : ∀ i, a i = y) (hw : ∑ i, w i = 1) :
    emission w a y = 1 := by
  simpa [emission, h] using hw



theorem emission_normalized [Fintype T] (w : I → ℝ) (a : I → T)
    (hw : ∑ i, w i = 1) : ∑ y, emission w a y = 1 := by
  unfold emission
  rw [Finset.sum_comm]
  calc
    _ = ∑ i, w i := by
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_eq_single (a i)]
      · simp
      · intro y _ hy
        simp [Ne.symm hy]
      · simp
    _ = 1 := hw

theorem mixture_unchanged_at_impossible (w v : I → ℝ) (a : I → T) (y : T)
    (h : ∀ i, a i ≠ y) (base gate : ℝ) :
    base + gate * emission w a y = base + gate * emission v a y := by
  simp [impossible_emission _ a y h]

theorem mixture_changes_only_emission (old new base gate : ℝ) :
    (base + gate * new) - (base + gate * old) = gate * (new - old) := by ring

theorem oracle_upper_bound (base gate mass : ℝ) (hg : 0 ≤ gate) (hm : mass ≤ 1) :
    base + gate * mass ≤ base + gate := by
  nlinarith [mul_nonneg hg (sub_nonneg.mpr hm)]

/-- A residual cap bounds label mass by maximizing matching weights and minimizing
nonmatching weights. The two group totals may contain duplicate labels. -/
theorem capped_group_mass (x y upper lower : ℝ)
    (hx : 0 ≤ x) (hl : 0 ≤ lower) (hxu : x ≤ upper) (hly : lower ≤ y)
    (hxy : 0 < x + y) (hub : 0 < upper + lower) :
    x / (x + y) ≤ upper / (upper + lower) := by
  apply (div_le_div_iff₀ hxy hub).2
  have hcross : x * lower ≤ upper * y := calc
    x * lower ≤ upper * lower := mul_le_mul_of_nonneg_right hxu hl
    _ ≤ upper * y := mul_le_mul_of_nonneg_left hly (hx.trans hxu)
  nlinarith only [hcross]

end ConditionalSuccessor

#print axioms ConditionalSuccessor.impossible_emission
#print axioms ConditionalSuccessor.singleton_emission
#print axioms ConditionalSuccessor.emission_normalized
#print axioms ConditionalSuccessor.mixture_unchanged_at_impossible
#print axioms ConditionalSuccessor.mixture_changes_only_emission
#print axioms ConditionalSuccessor.oracle_upper_bound
#print axioms ConditionalSuccessor.capped_group_mass
