import Mathlib.Data.Matrix.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace SplitEmbeddingCoupling

/-- The direct asymmetric score is determined by the difference between
the two tables, after removing the symmetric tied-input contribution. -/
theorem score_skew_of_table_difference {α ι R : Type*} [Fintype ι] [CommRing R]
    (I O : α → ι → R) (a b : α) :
    (∑ j : ι, I a j * O b j) - (∑ j : ι, I b j * O a j) =
      ∑ j : ι, (I a j * (O b j - I b j) - (O a j - I a j) * I b j) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- Each independent coefficient column contributes a skew outer pair.
This exhibits the column-space restriction without assuming a rank theorem. -/
theorem skew_factorization {α ι ρ R : Type*} [Fintype ι] [Fintype ρ] [CommRing R]
    (I : α → ι → R) (C : α → ρ → R) (D : ρ → ι → R) (a b : α) :
    (∑ j : ι, (I a j * (∑ k : ρ, C b k * D k j) -
             (∑ k : ρ, C a k * D k j) * I b j)) =
      ∑ k : ρ, ((∑ j : ι, I a j * D k j) * C b k -
               C a k * (∑ j : ι, I b j * D k j)) := by
  simp only [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro j _
  ring

end SplitEmbeddingCoupling

#print axioms SplitEmbeddingCoupling.score_skew_of_table_difference
#print axioms SplitEmbeddingCoupling.skew_factorization
