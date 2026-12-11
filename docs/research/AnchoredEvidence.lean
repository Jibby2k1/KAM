import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

open Finset
open scoped BigOperators

namespace AnchoredEvidence

variable {V : Type*} [Fintype V]

noncomputable def crossEntropy (p q : V → ℝ) : ℝ :=
  ∑ i, -p i * Real.log (q i)

noncomputable def mixture (weight : ℝ) (truth anchor : V → ℝ) (i : V) : ℝ :=
  (truth i + weight * anchor i) / (1 + weight)

/-- If an authentic read and an irrelevant read have the same output, an
anchored objective is precisely cross entropy against a mixture, up to a
positive scalar and the anchor entropy constant. -/
theorem collision_objective (weight : ℝ) (truth anchor q : V → ℝ)
    (hweight : 0 ≤ weight) :
    crossEntropy truth q + weight * (crossEntropy anchor q - crossEntropy anchor anchor) =
      (1 + weight) * crossEntropy (mixture weight truth anchor) q - weight * crossEntropy anchor anchor := by
  have hden : (1 : ℝ) + weight ≠ 0 := ne_of_gt (add_pos_of_pos_of_nonneg zero_lt_one hweight)
  have hs : crossEntropy truth q + weight * crossEntropy anchor q =
      (1 + weight) * crossEntropy (mixture weight truth anchor) q := by
    unfold crossEntropy
    simp only [mul_sum, ← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    unfold mixture
    field_simp [hden]
    ring
  calc
    _ = (crossEntropy truth q + weight * crossEntropy anchor q) - weight * crossEntropy anchor anchor := by ring
    _ = _ := by rw [hs]

theorem mixture_normalized (weight : ℝ) (truth anchor : V → ℝ)
    (hweight : 0 ≤ weight) (ht : ∑ i, truth i = 1) (ha : ∑ i, anchor i = 1) :
    ∑ i, mixture weight truth anchor i = 1 := by
  have hden : (1 : ℝ) + weight ≠ 0 := ne_of_gt (add_pos_of_pos_of_nonneg zero_lt_one hweight)
  unfold mixture
  rw [← sum_div, sum_add_distrib, ← mul_sum, ht, ha, mul_one, div_self hden]

omit [Fintype V] in
/-- A collision contracts every coordinate of the ideal evidence correction
toward the context prediction by the same factor. -/
theorem collision_shrinkage (weight : ℝ) (truth anchor : V → ℝ) (i : V)
    (hweight : 0 ≤ weight) :
    mixture weight truth anchor i - anchor i = (truth i - anchor i) / (1 + weight) := by
  have hden : (1 : ℝ) + weight ≠ 0 := ne_of_gt (add_pos_of_pos_of_nonneg zero_lt_one hweight)
  unfold mixture
  field_simp [hden]
  ring


theorem log_score_strictly_proper (p q : V → ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hnp : ∑ i, p i = 1) (hnq : ∑ i, q i = 1) (hpq : p ≠ q) :
    crossEntropy p p < crossEntropy p q := by
  classical
  have differing : ∃ i, p i ≠ q i := by
    by_contra missing
    apply hpq
    funext i
    by_contra unequal
    exact missing ⟨i, unequal⟩
  obtain ⟨j, hj⟩ := differing
  have cancel (i : V) : p i * (q i / p i - 1) = q i - p i := by
    field_simp [(hp i).ne']
  have bound (i : V) : p i * Real.log (q i / p i) ≤ q i - p i := by
    rw [← cancel i]
    exact mul_le_mul_of_nonneg_left
      (Real.log_le_sub_one_of_pos (div_pos (hq i) (hp i))) (hp i).le
  have strict : p j * Real.log (q j / p j) < q j - p j := by
    rw [← cancel j]
    exact mul_lt_mul_of_pos_left
      (Real.log_lt_sub_one_of_pos (div_pos (hq j) (hp j))
        (fun h => hj ((div_eq_one_iff_eq (hp j).ne').mp h).symm)) (hp j)
  have sum_strict : (∑ i, p i * Real.log (q i / p i)) < (∑ i, (q i - p i)) :=
    sum_lt_sum (fun i _ => bound i) ⟨j, mem_univ j, strict⟩
  rw [sum_sub_distrib, hnq, hnp, sub_self] at sum_strict
  have sums : (∑ i, p i * Real.log (q i / p i)) = crossEntropy p p - crossEntropy p q := by
    unfold crossEntropy
    rw [← sum_sub_distrib]
    apply sum_congr rfl
    intro i _
    rw [Real.log_div (hq i).ne' (hp i).ne']
    ring
  exact sub_neg.mp (sums ▸ sum_strict)

/-- Among positive categorical outputs, a collision's unique optimal
prediction is the normalized mixture of truth and the context anchor. -/
theorem collision_optimum (weight : ℝ) (truth anchor q : V → ℝ)
    (hw : 0 ≤ weight) (ht : ∀ i, 0 < truth i) (ha : ∀ i, 0 < anchor i)
    (hq : ∀ i, 0 < q i) (hnt : ∑ i, truth i = 1) (hna : ∑ i, anchor i = 1)
    (hnq : ∑ i, q i = 1) (hne : mixture weight truth anchor ≠ q) :
    crossEntropy truth (mixture weight truth anchor) +
      weight * (crossEntropy anchor (mixture weight truth anchor) - crossEntropy anchor anchor) <
    crossEntropy truth q + weight * (crossEntropy anchor q - crossEntropy anchor anchor) := by
  have wpos : 0 < 1 + weight := add_pos_of_pos_of_nonneg zero_lt_one hw
  have mpos (i : V) : 0 < mixture weight truth anchor i :=
    div_pos (add_pos_of_pos_of_nonneg (ht i) (mul_nonneg hw (ha i).le)) wpos
  have proper := log_score_strictly_proper (mixture weight truth anchor) q mpos hq
    (mixture_normalized weight truth anchor hw hnt hna) hnq hne
  rw [collision_objective _ _ _ _ hw, collision_objective _ _ _ _ hw]
  exact sub_lt_sub_right (mul_lt_mul_of_pos_left proper wpos) _

end AnchoredEvidence

#print axioms AnchoredEvidence.collision_objective
#print axioms AnchoredEvidence.mixture_normalized
#print axioms AnchoredEvidence.collision_shrinkage

#print axioms AnchoredEvidence.log_score_strictly_proper
#print axioms AnchoredEvidence.collision_optimum
