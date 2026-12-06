import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith

open scoped RealInnerProductSpace

namespace KamWitnessRadius

variable {E I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- An inferior key cannot reach the witness unless its original gap fits
within the worst-case change allowed by the query radius. -/
theorem possible_competitor (q witness key delta : E) (radius : ℝ)
    (small : ‖delta‖ ≤ radius)
    (overtakes : ⟪q + delta, witness⟫ ≤ ⟪q + delta, key⟫) :
    ⟪q, witness-key⟫ ≤ radius*‖witness-key‖ := by
  have b : -⟪delta, witness-key⟫ ≤ ‖delta‖*‖witness-key‖ :=
    (neg_le_abs _).trans (abs_real_inner_le_norm _ _)
  have bd : ‖delta‖*‖witness-key‖ ≤ radius*‖witness-key‖ :=
    mul_le_mul_of_nonneg_right small (norm_nonneg _)
  rw [inner_sub_right] at b ⊢
  rw [inner_add_left, inner_add_left] at overtakes
  linarith

/-- If fewer than k bad keys can tie or beat a witness at this radius, any
top-k under perturbation includes some good value, even with adverse ties. -/
theorem fewer_competitors [DecidableEq I] (bad : Finset I) (key : I → E)
    (q witness delta : E) (radius : ℝ) (k : ℕ) (small : ‖delta‖ ≤ radius)
    (count : (bad.filter fun i =>
      ⟪q, witness-key i⟫ ≤ radius*‖witness-key i‖).card < k) :
    (bad.filter fun i => ⟪q + delta, witness⟫ ≤ ⟪q + delta, key i⟫).card < k := by
  apply lt_of_le_of_lt (Finset.card_le_card ?_) count
  intro i hi
  obtain ⟨hbad, ho⟩ := Finset.mem_filter.mp hi
  exact Finset.mem_filter.mpr ⟨hbad, possible_competitor _ _ _ _ _ small ho⟩

/-- An admissible top-k cannot be all bad inside the certified radius.
When the shortlist is all bad, its candidates must tie or beat the good witness. -/
theorem retained_good [DecidableEq I] (bad chosen : Finset I) (key : I → E)
    (q witness delta : E) (radius : ℝ) (k : ℕ) (small : ‖delta‖ ≤ radius)
    (count : (bad.filter fun i =>
      ⟪q, witness-key i⟫ ≤ radius*‖witness-key i‖).card < k)
    (large : k ≤ chosen.card)
    (top : chosen ⊆ bad → ∀ i ∈ chosen, ⟪q + delta, witness⟫ ≤ ⟪q + delta, key i⟫) :
    ∃ i ∈ chosen, i ∉ bad := by
  by_contra h
  have subset : chosen ⊆ bad := fun i hi => by
    by_contra hn
    exact h ⟨i, hi, hn⟩
  have reduced : chosen ⊆ bad.filter
      (fun i => ⟪q + delta, witness⟫ ≤ ⟪q + delta, key i⟫) :=
    fun i hi => Finset.mem_filter.mpr ⟨subset hi, top subset i hi⟩
  exact (not_lt_of_ge (large.trans (Finset.card_le_card reduced)))
    (fewer_competitors bad key q witness delta radius k small count)

#print axioms possible_competitor
#print axioms fewer_competitors
#print axioms retained_good

end KamWitnessRadius
