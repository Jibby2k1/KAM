import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace WriteCeilings

variable {ι : Type*}

noncomputable def vote (s : Finset ι) (good : ι → Bool) (w : ι → ℝ) : ℝ :=
  ∑ i ∈ s, if good i = true then w i else 0

/-- Preserving positions constrains the maximum possible correct vote
to the indicator of whether a correct value is already present. -/
theorem fixed_support_upper (s : Finset ι) (good : ι → Bool) (w : ι → ℝ)
    (positive : ∀ i ∈ s, 0 ≤ w i) (norm : (∑ i ∈ s, w i) = 1) :
    vote s good w ≤ if ∃ i ∈ s, good i = true then 1 else 0 := by
  classical
  unfold vote
  by_cases hit : ∃ i ∈ s, good i = true
  · rw [if_pos hit, ← norm]
    exact Finset.sum_le_sum fun i hi => by split_ifs <;> linarith [positive i hi]
  · rw [if_neg hit]
    apply le_of_eq
    apply Finset.sum_eq_zero
    intro i hi
    exact if_neg fun e => hit ⟨i, hi, e⟩

/-- A correct selected position attains the ceiling with a point mass. -/
theorem fixed_support_sharp [DecidableEq ι] (s : Finset ι) (good : ι → Bool)
    (j : ι) (hj : j ∈ s) (hg : good j = true) :
    ∃ w : ι → ℝ,
      (∀ i, 0 ≤ w i) ∧ (∑ i ∈ s, w i) = 1 ∧ vote s good w = 1 := by
  let w : ι → ℝ := fun i => if i = j then 1 else 0
  have nonneg_w (i : ι) : 0 ≤ w i := by
    unfold w
    split_ifs <;> norm_num
  have norm_w : (∑ i ∈ s, w i) = 1 := by
    rw [Finset.sum_eq_single j]
    · simp [w]
    · intro i _ hi
      simp [w, hi]
    · intro h
      exact False.elim (h hj)
  refine ⟨w, nonneg_w, norm_w, ?_⟩
  unfold vote
  rw [Finset.sum_eq_single j]
  · simp [w, hg]
  · intro i _ hi
    simp [w, hi]
  · intro h
    exact False.elim (h hj)

def mix (lex geo rate : ℝ) : ℝ := (1-rate)*lex+rate*geo

/-- At fixed nonnegative gate and dose, improving selected correct mass
cannot decrease the true-token probability. -/
theorem correct_mass_monotone
    (lex decoder dose rate oldVote newVote : ℝ) (hd : 0 ≤ dose) (hg : 0 ≤ rate)
    (hv : oldVote ≤ newVote) :
    mix lex ((1-dose)*decoder+dose*oldVote) rate ≤
      mix lex ((1-dose)*decoder+dose*newVote) rate := by
  unfold mix
  exact add_le_add_left
    (mul_le_mul_of_nonneg_left (add_le_add_left (mul_le_mul_of_nonneg_left hv hd) _) hg) _

/-- With the two component distributions fixed, the best target-aware gate
is attained at an endpoint of the admissible unit interval. -/
theorem gate_ceiling (lex geo rate : ℝ) (hg0 : 0 ≤ rate) (hg1 : rate ≤ 1) :
    mix lex geo rate ≤ max lex geo ∧
    ∃ r : ℝ, 0 ≤ r ∧ r ≤ 1 ∧ mix lex geo r = max lex geo := by
  constructor
  · unfold mix
    calc
      (1-rate)*lex+rate*geo ≤ (1-rate)*max lex geo+rate*max lex geo :=
        add_le_add (mul_le_mul_of_nonneg_left (le_max_left _ _) (sub_nonneg.mpr hg1))
                   (mul_le_mul_of_nonneg_left (le_max_right _ _) hg0)
      _ = max lex geo := by ring
  · by_cases h : geo ≤ lex
    · exact ⟨0, by norm_num, by norm_num, by simp [mix, max_eq_left h]⟩
    · exact ⟨1, by norm_num, by norm_num, by simp [mix, max_eq_right (le_of_not_ge h)]⟩

#print axioms fixed_support_upper
#print axioms fixed_support_sharp
#print axioms correct_mass_monotone
#print axioms gate_ceiling

end WriteCeilings
