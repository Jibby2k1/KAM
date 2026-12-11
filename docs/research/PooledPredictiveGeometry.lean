import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace PooledPredictiveGeometry

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- Pooling scales the sum of all cross-host predictive inner products,
    including correlated errors. -/
theorem scaled_sum_energy {ι : Type*} (s : Finset ι) (x : ι → E) (scale : ℝ)
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (symmetric : ∀ a c, b a c = b c a) :
    b (scale • (∑ i ∈ s, x i)) (scale • (∑ i ∈ s, x i)) =
      scale ^ 2 * (∑ i ∈ s, ∑ j ∈ s, b (x i) (x j)) := by
  simp only [map_smul, LinearMap.smul_apply, smul_eq_mul]
  rw [← mul_assoc, ← pow_two]
  congr 1
  rw [map_sum]
  refine Finset.sum_congr rfl ?_
  intro i _
  rw [symmetric (∑ j ∈ s, x j) (x i)]
  exact map_sum (b (x i)) _ _

/-- Uncorrelated host errors give only diagonal contributions in the local
    metric. The orthogonality is a hypothesis about the supplied vectors. -/
theorem scaled_sum_energy_orthogonal {ι : Type*} (s : Finset ι) (x : ι → E) (scale : ℝ)
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (symmetric : ∀ a c, b a c = b c a)
    (orthogonal : ∀ i ∈ s, ∀ j ∈ s, i ≠ j → b (x i) (x j) = 0) :
    b (scale • (∑ i ∈ s, x i)) (scale • (∑ i ∈ s, x i)) =
      scale ^ 2 * (∑ i ∈ s, b (x i) (x i)) := by
  classical
  rw [scaled_sum_energy s x scale b symmetric]
  congr 1
  refine Finset.sum_congr rfl ?_
  intro i hi
  exact Finset.sum_eq_single_of_mem i hi fun j hj different =>
    orthogonal i hi j hj different.symm

end PooledPredictiveGeometry

#print axioms PooledPredictiveGeometry.scaled_sum_energy
#print axioms PooledPredictiveGeometry.scaled_sum_energy_orthogonal
