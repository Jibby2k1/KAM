import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace AttentionPairPermutation

/-- A scalar coordinate of an attention read, with an additional fixed bank
represented by its mass and weighted value sum. -/
noncomputable def read {ι : Type*} [Fintype ι] (w v : ι → ℝ) (mass write : ℝ) : ℝ :=
  (write + ∑ i, w i * v i) / (mass + ∑ i, w i)

/-- At a fixed query, jointly rearranging visible weight-value pairs has no
effect on any coordinate of the read. -/
theorem swap_pairs {ι : Type*} [Fintype ι] (e : Equiv.Perm ι)
    (w v : ι → ℝ) (mass write : ℝ) :
    read (fun i => w (e i)) (fun i => v (e i)) mass write = read w v mass write := by
  unfold read
  rw [Equiv.sum_comp e (fun i => w i * v i), Equiv.sum_comp e w]

/-- Rearranging only the two values preserves attention mass but can change
the read. The contrast factors into weight and value differences. -/
theorem swap_values (a b u v mass write : ℝ) :
    (write + a*u + b*v)/(mass+a+b) - (write + a*v + b*u)/(mass+a+b) =
      (a-b)*(u-v)/(mass+a+b) := by
  rw [← sub_div]
  congr 1
  ring

#print axioms swap_pairs
#print axioms swap_values

end AttentionPairPermutation
