import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace AngularScoreGeometry

/-- Coordinate dot score, used after normalization in cosine retrieval. -/
def dot {d : Type*} (axis : Finset d) (x y : d → ℝ) : ℝ :=
  ∑ j ∈ axis, x j * y j

/-- Adding a direction to each query gives an exact sum of scores
from the shared direction and the query-specific residual. -/
theorem shared_plus_residual {d : Type*} (axis : Finset d)
    (shared residual key : d → ℝ) :
    dot axis (fun j => shared j + residual j) key =
      dot axis shared key + dot axis residual key := by
  simp only [dot, add_mul, Finset.sum_add_distrib]

/-- If the common-direction gap is larger than the largest tolerated
query-dependent deviation in the gap, the order cannot reverse. -/
theorem common_direction_preserves_rank {d : Type*} (axis : Finset d)
    (shared residual better worse : d → ℝ) (bound : ℝ)
    (h : bound < dot axis shared better - dot axis shared worse)
    (variation : |dot axis residual better - dot axis residual worse| ≤ bound) :
    dot axis (fun j => shared j + residual j) worse <
      dot axis (fun j => shared j + residual j) better := by
  rw [shared_plus_residual, shared_plus_residual]
  have low := (abs_le.mp variation).1
  linarith

/-- Squared norm of the sum equals summed pairwise cosine scores
when the input vectors are unit length. No angle is required in the statement. -/
theorem summed_dot_eq_squared_sum {ι d : Type*} (s : Finset ι)
    (axis : Finset d) (v : ι → d → ℝ) :
    (∑ i ∈ s, ∑ k ∈ s, dot axis (v i) (v k)) =
    ∑ j ∈ axis, (∑ i ∈ s, v i j) ^ 2 := by
  simp only [dot]
  simp_rw [Finset.sum_comm (s := s) (t := axis)]
  apply Finset.sum_congr rfl
  intro j _
  rw [pow_two, Finset.sum_mul]
  congr 1
  funext i
  rw [Finset.mul_sum]

#print axioms shared_plus_residual
#print axioms common_direction_preserves_rank
#print axioms summed_dot_eq_squared_sum

end AngularScoreGeometry
