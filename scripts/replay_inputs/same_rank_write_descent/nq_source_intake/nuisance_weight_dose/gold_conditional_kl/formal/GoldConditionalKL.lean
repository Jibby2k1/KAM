import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace GoldConditionalKL

open scoped BigOperators

noncomputable def contribution (p q : ℝ) : ℝ :=
  p * (Real.log p - Real.log q)

/-- The nongold vocabulary splits into a mass term and weighted conditional divergence. -/
theorem nongold_decomposition {ι : Type*} (bank : Finset ι) (p q : ι → ℝ) (r s : ℝ)
    (hr : 0 < r) (hs : 0 < s) (hp : ∀ i ∈ bank, 0 < p i) (hq : ∀ i ∈ bank, 0 < q i)
    (normalized : ∑ i ∈ bank, p i = 1) :
    (∑ i ∈ bank, contribution (r * p i) (s * q i)) =
      contribution r s + r * ∑ i ∈ bank, contribution (p i) (q i) := by
  conv_rhs =>
    rw [← one_mul (contribution r s), ← normalized]
  rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  unfold contribution
  rw [Real.log_mul hr.ne' (hp i hi).ne', Real.log_mul hs.ne' (hq i hi).ne']
  ring

/-- For one gold token, its binary probability KL plus the weighted nongold KL is the full KL. -/
theorem gold_partition {ι : Type*} (bank : Finset ι) (p q : ι → ℝ) (a b : ℝ)
    (ha : a < 1) (hb : b < 1) (hp : ∀ i ∈ bank, 0 < p i) (hq : ∀ i ∈ bank, 0 < q i)
    (normalized : ∑ i ∈ bank, p i = 1) :
    contribution a b + (∑ i ∈ bank, contribution ((1-a) * p i) ((1-b) * q i)) =
      (contribution a b + contribution (1-a) (1-b)) +
        (1-a) * ∑ i ∈ bank, contribution (p i) (q i) := by
  rw [nongold_decomposition bank p q (1-a) (1-b) (sub_pos.mpr ha) (sub_pos.mpr hb) hp hq normalized]
  ring

/-- Same gold probability, strict KL under redistribution among two other tokens. -/
theorem equal_gold_positive_full_kl :
    contribution (1/2) (1/2) + contribution (1-1/2) (1-1/2) = 0 ∧
    contribution (1/2) (1/2) + contribution (1/4) (3/8) + contribution (1/4) (1/8) =
      Real.log (4/3) / 4 ∧ 0 < Real.log (4/3) / 4 := by
  have a : Real.log (1/4) - Real.log (3/8) = Real.log (2/3) := by
    rw [← Real.log_div (by norm_num : (1:ℝ)/4 ≠ 0) (by norm_num : (3:ℝ)/8 ≠ 0)]
    norm_num
  have b : Real.log (1/4) - Real.log (1/8) = Real.log 2 := by
    rw [← Real.log_div (by norm_num : (1:ℝ)/4 ≠ 0) (by norm_num : (1:ℝ)/8 ≠ 0)]
    norm_num
  have sum : Real.log (2/3) + Real.log 2 = Real.log (4/3) := by
    rw [← Real.log_mul (by norm_num : (2:ℝ)/3 ≠ 0) (by norm_num : (2:ℝ) ≠ 0)]
    norm_num
  constructor
  · simp [contribution]
  · constructor
    · unfold contribution
      rw [a, b]
      linarith only [sum]
    · exact div_pos (Real.log_pos (by norm_num)) (by norm_num)

end GoldConditionalKL

#print axioms GoldConditionalKL.nongold_decomposition
#print axioms GoldConditionalKL.gold_partition
#print axioms GoldConditionalKL.equal_gold_positive_full_kl
