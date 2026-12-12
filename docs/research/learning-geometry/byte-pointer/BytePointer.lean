import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace BytePointer
noncomputable section
variable {n : ℕ}

def adjust (p b v m : ℝ) := p * (1 - m + m * v / b)

theorem byte_mass (p : Fin n → ℝ) (b v m : ℝ)
    (hp : ∑ i, p i = b) (hb : 0 < b) :
    (∑ i, adjust (p i) b v m) = (1 - m) * b + m * v := by
  unfold adjust
  rw [← Finset.sum_mul, hp]
  field_simp

theorem total (b v : Fin n → ℝ) (m : ℝ) (hb : ∑ i, b i = 1)
    (hv : ∑ i, v i = 1) :
    (∑ i, ((1-m) * b i + m * v i)) = 1 := by
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hb, hv]
  ring

theorem conditional_odds (p q b v m : ℝ) :
    adjust p b v m * q = adjust q b v m * p := by
  unfold adjust
  ring

theorem improves (p b v m : ℝ) (hp : 0 < p) (hb : 0 < b) (hm : 0 < m) :
    p < adjust p b v m ↔ b < v := by
  unfold adjust
  have eq : p * (1 - m + m * v / b) - p = p * m / b * (v - b) := by
    field_simp
    ring
  rw [← sub_pos, eq, mul_pos_iff_of_pos_left (div_pos (mul_pos hp hm) hb), sub_pos]

end
end BytePointer
#print axioms BytePointer.byte_mass
#print axioms BytePointer.total
#print axioms BytePointer.conditional_odds
#print axioms BytePointer.improves
