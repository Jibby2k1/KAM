import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace ProjectedValueWrite

variable {ι : Type*} [Fintype ι]

noncomputable def tilt (e z : ι → ℝ) : ℝ :=
  ∑ i, e i * z i

/-- The restriction to a common decoder subspace makes identical decoder rows
    indistinguishable to a value write, independently of the write vector. -/
theorem identical_rows (a b z : ι → ℝ) (h : ∀ i, a i = b i) :
    tilt a z = tilt b z := by
  unfold tilt
  exact Finset.sum_congr rfl (fun i _ => by rw [h i])

/-- The contrast for a difference-aligned write is the squared row distance. -/
theorem difference_aligned_contrast (a b : ι → ℝ) :
    tilt a (fun i => a i - b i) - tilt b (fun i => a i - b i) =
    ∑ i, (a i - b i)^2 := by
  unfold tilt
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  ring

/-- Distinct decoder rows can be ordered by a write in the common subspace. -/
theorem distinct_rows_order (a b : ι → ℝ) (j : ι) (h : a j ≠ b j) :
    tilt b (fun i => a i - b i) < tilt a (fun i => a i - b i) := by
  classical
  have pos : 0 < (a j - b j)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h)
  have sum_le : (a j - b j)^2 ≤ ∑ i, (a i - b i)^2 :=
    Finset.single_le_sum (f := fun i => (a i - b i)^2)
      (fun i _ => sq_nonneg _) (Finset.mem_univ j)
  have bound := lt_of_lt_of_le pos sum_le
  rw [← difference_aligned_contrast] at bound
  exact sub_pos.mp bound

/-- When the two base logits agree, softmax normalization and a shared
    positive mixture weight preserve a strict ordering of the two tilts. -/
theorem mixture_preserves_pair_order (base a b normal mass : ℝ)
    (h : a < b) (hn : 0 < normal) (hm : 0 < mass) :
    (1-mass) * Real.exp base + mass * (Real.exp (base+a) / normal) <
    (1-mass) * Real.exp base + mass * (Real.exp (base+b) / normal) := by
  apply add_lt_add_left
  apply mul_lt_mul_of_pos_left _ hm
  apply div_lt_div_of_pos_right _ hn
  exact Real.exp_lt_exp.mpr (add_lt_add_left h base)

#print axioms identical_rows
#print axioms difference_aligned_contrast
#print axioms distinct_rows_order
#print axioms mixture_preserves_pair_order

end ProjectedValueWrite
