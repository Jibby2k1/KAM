import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
open Finset Real
namespace Route
noncomputable def mix (p q w : ℝ) := (1-w)*p+w*q
theorem tangent (p q w v : ℝ) (h : 0 < mix p q w) (k : 0 < mix p q v) :
    (v-w)*((p-q)/mix p q w) ≤ log (mix p q w) - log (mix p q v) := by
  have a := Real.log_le_sub_one_of_pos (div_pos k h)
  rw [Real.log_div k.ne' h.ne'] at a
  have b : (v-w)*((p-q)/mix p q w) = 1 - mix p q v / mix p q w := by
    field_simp
    unfold mix
    ring
  linarith
variable {E : Type} [Fintype E]
theorem certificate (p q w v : E → ℝ)
    (h : ∀ i, 0 < mix (p i) (q i) (w i))
    (k : ∀ i, 0 < mix (p i) (q i) (v i))
    (orth : 0 ≤ ∑ i, (v i-w i)*((p i-q i)/mix (p i) (q i) (w i))) :
    (∑ i, -log (mix (p i) (q i) (w i))) ≤ ∑ i, -log (mix (p i) (q i) (v i)) := by
  have a := le_trans orth (sum_le_sum (fun i _ => tangent _ _ _ _ (h i) (k i)))
  rw [sum_sub_distrib] at a
  rw [sum_neg_distrib, sum_neg_distrib]
  linarith
theorem spanZero {D : Type} [Fintype D] (x : D → E → ℝ) (g : E → ℝ) (c : D → ℝ)
    (h : ∀ j, ∑ i, x j i * g i = 0) :
    ∑ i, (∑ j, c j * x j i) * g i = 0 := by
  simp_rw [sum_mul, mul_assoc]
  rw [sum_comm]
  simp_rw [← mul_sum, h, mul_zero, sum_const_zero]
#print axioms tangent
#print axioms certificate
#print axioms spanZero
end Route
