import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Logic.Function.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.MarginalCoupling

variable {I A Ω : Type*} [Fintype I] [Fintype Ω]

/-- This tests the coordinate laws by integrating arbitrary scalar coordinate functions. -/
def sameMarginals (left right : Ω → I → A) (p q : Ω → ℝ) : Prop :=
  ∀ i (feature : A → ℝ), (∑ o, p o * feature (left o i)) = ∑ o, q o * feature (right o i)

/-- Equal coordinate marginals and total mass preserve every additive readout. -/
theorem additive_invariant (left right : Ω → I → A) (p q : Ω → ℝ)
    (hMass : (∑ o, p o) = ∑ o, q o)
    (hMarg : sameMarginals left right p q) (offset : ℝ) (component : I → A → ℝ) :
    (∑ o, p o * (offset + ∑ i, component i (left o i))) =
      ∑ o, q o * (offset + ∑ i, component i (right o i)) := by
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.mul_sum]
  rw [hMass]
  congr 1
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)]
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ) (f := fun o i => q o * component i (right o i))]
  exact Finset.sum_congr rfl (fun i _ => hMarg i (component i))

section Updates

variable [DecidableEq I]

def hybrid (base state : I → A) (axis : I) : I → A :=
  Function.update base axis (state axis)

def anchorCoupling (base state : I → A) (selected sample : I) : I → A :=
  if sample = selected then state else base

/-- The anchor and one-coordinate hybrids have identical lists of coordinate values up to ordering. -/
theorem anchored_coordinate_sum (base state : I → A) (selected : I) (feature : A → ℝ) :
    (∑ sample, feature (hybrid base state sample selected)) =
      ∑ sample, feature (anchorCoupling base state selected sample selected) := by
  refine Finset.sum_congr rfl ?_
  intro sample _
  by_cases hs : sample = selected
  · subst sample
    simp [hybrid, anchorCoupling]
  · simp [hybrid, anchorCoupling, hs, Ne.symm hs]

/-- The sum of a finite function for one selected sample and repeats of a fixed value. -/
theorem anchored_score_sum (score : (I → A) → ℝ) (base state : I → A) (selected : I) :
    (∑ sample, score (anchorCoupling base state selected sample)) =
      score state + ((Fintype.card I : ℝ) - 1) * score base := by
  classical
  have hm : selected ∈ (Finset.univ : Finset I) := Finset.mem_univ _
  rw [← Finset.sum_erase_add _ _ hm]
  have hTerms :
      (∑ sample ∈ Finset.univ.erase selected, score (anchorCoupling base state selected sample)) =
        ∑ _sample ∈ Finset.univ.erase selected, score base := by
    refine Finset.sum_congr rfl ?_
    intro sample hs
    have hne := (Finset.mem_erase.mp hs).1
    simp [anchorCoupling, hne]
  rw [hTerms]
  simp only [anchorCoupling, if_true, Finset.sum_const, nsmul_eq_mul]
  have hn := Finset.card_erase_add_one hm
  rw [Finset.card_univ] at hn
  have hn' : ((Finset.univ.erase selected).card : ℝ) + 1 = Fintype.card I := by exact_mod_cast hn
  rw [show ((Finset.univ.erase selected).card : ℝ) = Fintype.card I - 1 by linarith]
  ring

/-- Pick any fixed sample for the full state, and use a separate swap for each coordinate. -/
theorem anchored_uniform_marginals (base state : I → A) (selected : I) :
    sameMarginals (hybrid base state) (anchorCoupling base state selected) (fun _ => 1) (fun _ => 1) := by
  intro i feature
  simp only [one_mul]
  have hLeft := anchored_coordinate_sum base state i feature
  have hSel := anchored_score_sum (fun z => feature (z i)) base state selected
  have hHere := anchored_score_sum (fun z => feature (z i)) base state i
  exact hLeft.trans (hHere.trans hSel.symm)

/-- Probe all equal-marginal uniform couplings to recover a coordinate-additive representation. -/
theorem invariant_implies_additive (score : (I → A) → ℝ) (base : I → A) (selected : I)
    (h : ∀ (left right : I → I → A),
      sameMarginals left right (fun _ => 1) (fun _ => 1) → (∑ o, score (left o)) = ∑ o, score (right o)) :
    ∀ state, score state = score base + ∑ i, (score (hybrid base state i) - score base) := by
  intro state
  have ha := h _ _ (anchored_uniform_marginals base state selected)
  rw [anchored_score_sum] at ha
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  linarith

/-- A single anchor test gives a concrete equal-marginal witness whenever its additive residual is nonzero. -/
theorem anchor_nonadditivity_witness (score : (I → A) → ℝ) (base state : I → A) (selected : I)
    (h : score state ≠ score base + ∑ i, (score (hybrid base state i) - score base)) :
    ∃ (left right : I → I → A),
      sameMarginals left right (fun _ => 1) (fun _ => 1) ∧ (∑ o, score (left o)) ≠ ∑ o, score (right o) := by
  refine ⟨hybrid base state, anchorCoupling base state selected,
    anchored_uniform_marginals base state selected, ?_⟩
  intro hs
  rw [anchored_score_sum] at hs
  apply h
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  linarith


end Updates

omit [Fintype I] in
/-- Matched marginals make the product interaction difference independent of the common origin. -/
theorem centered_cross_difference (left right : Ω → I → ℝ) (p q : Ω → ℝ)
    (hMass : (∑ o, p o) = ∑ o, q o) (hMarg : sameMarginals left right p q)
    (i j : I) (u v : ℝ) :
    (∑ o, p o * ((left o i - u) * (left o j - v))) -
        (∑ o, q o * ((right o i - u) * (right o j - v))) =
      (∑ o, p o * (left o i * left o j)) - ∑ o, q o * (right o i * right o j) := by
  have expand (states : Ω → I → ℝ) (w : Ω → ℝ) :
      (∑ o, w o * ((states o i - u) * (states o j - v))) =
        (∑ o, w o * (states o i * states o j)) -
        v * (∑ o, w o * states o i) - u * (∑ o, w o * states o j) +
        u * v * (∑ o, w o) := by
    simp only [Finset.mul_sum]
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl ?_
    intro o _
    ring
  rw [expand, expand, hMass, hMarg i (fun x => x), hMarg j (fun x => x)]
  ring

/-- A change in weighted score at fixed coordinate laws certifies failure of additive separability. -/
theorem mismatch_excludes_additivity (left right : Ω → I → A) (p q : Ω → ℝ)
    (score : (I → A) → ℝ) (hMass : (∑ o, p o) = ∑ o, q o)
    (hMarg : sameMarginals left right p q)
    (hChange : (∑ o, p o * score (left o)) ≠ ∑ o, q o * score (right o)) :
    ¬ ∃ (offset : ℝ) (parts : I → A → ℝ), ∀ x, score x = offset + ∑ i, parts i (x i) := by
  intro h
  obtain ⟨offset, parts, hrep⟩ := h
  apply hChange
  simp only [hrep]
  exact additive_invariant left right p q hMass hMarg offset parts

/-- The difference of two centered quadratic moment averages only involves off-diagonal pairs. -/
theorem quadratic_diagonal_cancels (left right : Ω → I → ℝ) (p q : Ω → ℝ)
    (hMarg : sameMarginals left right p q) (center : I → ℝ) (weight : I → ℝ) :
    (∑ o, p o * (∑ i, weight i * (left o i - center i)^2)) =
      ∑ o, q o * (∑ i, weight i * (right o i - center i)^2) := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)]
  rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
    (f := fun o i => q o * (weight i * (right o i - center i)^2))]
  exact Finset.sum_congr rfl (fun i _ => hMarg i (fun v => weight i * (v - center i)^2))

end KAM.MarginalCoupling
