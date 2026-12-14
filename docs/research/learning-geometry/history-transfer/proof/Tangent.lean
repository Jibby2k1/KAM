import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
namespace Tangent
variable {ι : Type} (s : Finset ι) (p x d : ι → ℝ)
noncomputable def energy (b : ℝ) := ∑ i ∈ s, p i * (d i - b * x i)^2
noncomputable def xx := ∑ i ∈ s, p i * x i ^ 2
noncomputable def xd := ∑ i ∈ s, p i * x i * d i
theorem orthogonal (c : ℝ) (hc : xd s p x d = c * xx s p x) :
    ∑ i ∈ s, p i * x i * (d i - c * x i) = 0 := by
  have e : (∑ i ∈ s, p i * x i * (d i - c * x i)) = xd s p x d - c * xx s p x := by
    unfold xd xx
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e, hc, sub_self]
theorem split (b c : ℝ) (hc : xd s p x d = c * xx s p x) :
    energy s p x d b = energy s p x d c + (b-c)^2 * xx s p x := by
  have e : energy s p x d b = energy s p x d c + (b-c)^2 * xx s p x -
      (2*(b-c)) * ∑ i ∈ s, p i * x i * (d i - c*x i) := by
    unfold energy xx
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e, orthogonal s p x d c hc, mul_zero, sub_zero]
theorem unique (b : ℝ) (h : 0 < xx s p x) (hb : b ≠ xd s p x d / xx s p x) :
    energy s p x d (xd s p x d / xx s p x) < energy s p x d b := by
  rw [split s p x d b _ (div_mul_cancel₀ (xd s p x d) h.ne').symm]
  exact lt_add_of_pos_right _ (mul_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hb)) h)
#print axioms orthogonal
#print axioms split
#print axioms unique
end Tangent
