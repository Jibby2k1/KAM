import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace Orthogonal
noncomputable section
variable {I J : Type} [Fintype I] [Fintype J]

def pairing (p d h : I → ℝ) := ∑ i, d i * h i / p i

theorem block (p h : I → ℝ) (a : ℝ) (hp : ∀ i, 0 < p i) (hz : ∑ i, h i = 0) :
    pairing p (fun i => a*p i) h = 0 := by
  unfold pairing
  calc
    _ = ∑ i, a*h i := by
      apply Finset.sum_congr rfl
      intro i _
      have hi := hp i
      field_simp
    _ = 0 := by rw [← Finset.mul_sum, hz, mul_zero]

theorem twoGroups (p h : I → ℝ) (q k : J → ℝ) (a b : ℝ)
    (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (hh : ∑ i, h i = 0) (hk : ∑ i, k i = 0) :
    pairing p (fun i => a*p i) h + pairing q (fun i => b*q i) k = 0 := by
  rw [block p h a hp hh, block q k b hq hk, zero_add]

theorem tilt (p z d : ℝ) (hz : 0 < z) :
    (d*p)/z - p = (d/z - 1)*p := by
  field_simp

theorem conditionalSum (p y : I → ℝ) (a : ℝ) (ha : 0 < a)
    (hp : ∑ i, p i = a) (hy : ∑ i, y i = 1) :
    ∑ i, (p i / a - y i) = 0 := by
  rw [Finset.sum_sub_distrib, hy]
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul, hp, mul_inv_cancel₀ ha.ne', sub_self]

def dot3 (x y z a b c : ℝ) := x*a + y*b + z*c

-- Three equiprobable tokens. Double the weight of the first two.
-- Their new probabilities are 2/5, 2/5, 1/5. Target is token one.
def coupling (u v w : ℝ) :=
  dot3 (1/15) (1/15) (-2/15) u v w * dot3 (-1/2) (1/2) 0 u v w

theorem euclideanZero :
    dot3 (1/15) (1/15) (-2/15) (-1/2) (1/2) 0 = 0 := by unfold dot3; ring

theorem eitherSign (s : ℝ) :
    coupling s 0 0 = -s^2/30 ∧ coupling 0 s 0 = s^2/30 := by
  unfold coupling dot3
  constructor <;> ring

theorem offsetInvariant (u v w t : ℝ) :
    coupling (u+t) (v+t) (w+t) = coupling u v w := by
  unfold coupling dot3
  ring

end
end Orthogonal
#print axioms Orthogonal.block
#print axioms Orthogonal.twoGroups
#print axioms Orthogonal.tilt
#print axioms Orthogonal.conditionalSum
#print axioms Orthogonal.euclideanZero
#print axioms Orthogonal.eitherSign
#print axioms Orthogonal.offsetInvariant
