import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

namespace RankBudget
open Real

-- A comprises the eligible competitors strictly above the true token.
theorem rank_mass {ι : Type} (A : Finset ι) (w : ι → ℝ) (p G : ℝ)
    (higher : ∀ i ∈ A, p < w i) (budget : p + ∑ i ∈ A, w i ≤ G) :
    ((A.card : ℝ) + 1) * p ≤ G := by
  have h := Finset.sum_le_sum (s := A) (f := fun _ => p) (g := w)
    (fun i hi => (higher i hi).le)
  simp only [Finset.sum_const, nsmul_eq_mul] at h
  linarith

theorem efficiency {p G r : ℝ} (g : 0 < G) (h : r*p ≤ G) :
    r*p/G ≤ 1 := by
  exact (div_le_iff₀ g).mpr (by simpa using h)

theorem decomposition {p G r : ℝ} (a : 0 < p) (b : 0 < G) (c : 0 < r) :
    -log p = -log G + log r - log (r*p/G) := by
  rw [log_div (mul_pos c a).ne' b.ne', log_mul c.ne' a.ne']
  linarith

theorem compensation {p q G H r s : ℝ} (a : 0 < p) (b : 0 < G)
    (c : 0 < H) (d : 0 < r) (e : 0 < s) :
    p < q ↔ s/r < H/G * ((s*q/H)/(r*p/G)) := by
  have u : r*p/G > 0 := div_pos (mul_pos d a) b
  rw [← mul_div_assoc, lt_div_iff₀ u]
  field_simp
  rw [div_lt_div_iff_of_pos_right b]
  constructor
  · intro h; exact mul_lt_mul_of_pos_left h e
  · intro h; by_contra! he; exact (not_lt_of_ge (mul_le_mul_of_nonneg_left he e.le)) h

-- Two genuine three-token distributions, target first. One competitor overtakes.
theorem counterexample :
    (34:ℝ)+33+33=100 ∧ (36:ℝ)+37+27=100 ∧
    (33:ℝ)<34 ∧ (37:ℝ)>36 ∧ (27:ℝ)<36 ∧ (34:ℝ)<36 := by
  norm_num
end RankBudget
#print axioms RankBudget.rank_mass
#print axioms RankBudget.efficiency
#print axioms RankBudget.decomposition
#print axioms RankBudget.compensation
#print axioms RankBudget.counterexample
