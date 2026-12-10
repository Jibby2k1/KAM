import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators
open Finset

namespace AppendEmbeddingRank

variable {V H K : Type*} [Fintype K]

def correction (c : V → K → ℝ) (d : K → H → ℝ) (v : V) (h : H) : ℝ :=
  ∑ k, c v k * d k h

/-- Every appended coefficient matrix gives the same function at zero directions. -/
theorem preserve_at_append (old : V → H → ℝ) (c : V → K → ℝ) :
    (fun v h => old v h + correction c (fun _ _ => 0) v h) = old := by
  funext v h
  simp [correction]

/-- During a paired perturbation, the new coefficient increment enters
    only in the quadratic term. The displayed identity is exact. -/
theorem exact_perturbation (c dc : V → K → ℝ) (dd : K → H → ℝ)
    (t : ℝ) (v : V) (h : H) :
    correction (fun i k => c i k + t * dc i k) (fun k j => t * dd k j) v h =
      t * correction c dd v h + t^2 * correction dc dd v h := by
  unfold correction
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact sum_congr rfl fun k _ => by ring

/-- Pairing the first-order table change with its gradient projects the
    table gradient onto the appended coefficient span by transpose. -/
theorem projected_direction [Fintype V] [Fintype H] (g : V → H → ℝ) (c : V → K → ℝ) (dd : K → H → ℝ) :
    (∑ v, ∑ h, g v h * correction c dd v h) =
      ∑ k, ∑ h, (∑ v, c v k * g v h) * dd k h := by
  unfold correction
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  calc
    _ = ∑ v, ∑ k, ∑ h, g v h * (c v k * dd k h) := by
      exact sum_congr rfl fun v _ => sum_comm
    _ = ∑ k, ∑ v, ∑ h, g v h * (c v k * dd k h) := sum_comm
    _ = ∑ k, ∑ h, ∑ v, g v h * (c v k * dd k h) := by
      exact sum_congr rfl fun k _ => sum_comm
    _ = _ := by
      apply sum_congr rfl
      intro k _
      apply sum_congr rfl
      intro h _
      exact sum_congr rfl fun v _ => by ring

end AppendEmbeddingRank

#print axioms AppendEmbeddingRank.preserve_at_append
#print axioms AppendEmbeddingRank.exact_perturbation
#print axioms AppendEmbeddingRank.projected_direction
