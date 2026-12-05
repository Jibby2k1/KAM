import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.LinearAlgebra.Dimension.RankNullity
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

open scoped BigOperators

namespace LocalBottleneck

/-- If each tap reads one shared reduced token, directions in that
reduction's kernel leave the combined local contribution unchanged. -/
theorem shared_kernel {I E C O : Type} [Fintype I]
    [AddCommGroup E] [AddCommGroup C] [AddCommGroup O]
    [Module ℝ E] [Module ℝ C] [Module ℝ O]
    (reduce : E →ₗ[ℝ] C) (tap : I → C →ₗ[ℝ] O)
    (tokens changes : I → E) (invisible : ∀ i, reduce (changes i) = 0) :
    ∑ i, tap i (reduce (tokens i + changes i)) =
      ∑ i, tap i (reduce (tokens i)) := by
  apply Finset.sum_congr rfl
  intro i _
  rw [map_add, invisible, add_zero]

/-- A shared 32-to-11 linear tokenizer has at least 21 invisible
continuous input dimensions, regardless of the number of later taps. -/
theorem dimensions (reduce : (Fin 32 → ℝ) →ₗ[ℝ] (Fin 11 → ℝ)) :
    21 ≤ Module.finrank ℝ (LinearMap.ker reduce) := by
  have range_max := Submodule.finrank_le (LinearMap.range reduce)
  have total := LinearMap.finrank_range_add_finrank_ker reduce
  simp at range_max total
  omega

end LocalBottleneck

#print axioms LocalBottleneck.shared_kernel
#print axioms LocalBottleneck.dimensions
