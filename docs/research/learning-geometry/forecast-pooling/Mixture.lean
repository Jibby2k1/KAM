import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Mixture
open Real
noncomputable def win (p q : ℝ) := log p - log ((p+q)/2)
noncomputable def swap (p q : ℝ) := log p - log q

theorem bound (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    2 * win p q ≤ swap p q := by
  have h : p*q ≤ ((p+q)/2)^2 := by nlinarith [sq_nonneg (p-q)]
  have l := Real.log_le_log (mul_pos hp hq) h
  rw [Real.log_mul hp.ne' hq.ne', Real.log_pow] at l
  norm_num at l
  unfold win swap
  linarith

theorem strict (p q : ℝ) (hp : 0 < p) (hq : 0 < q) (hne : p ≠ q) :
    2 * win p q < swap p q := by
  have h : p*q < ((p+q)/2)^2 := by nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hne)]
  have l := Real.log_lt_log (mul_pos hp hq) h
  rw [Real.log_mul hp.ne' hq.ne', Real.log_pow] at l
  norm_num at l
  unfold win swap
  linarith

theorem sameTarget (p q : ℝ) (hp : 0 < p) (hq : 0 < q) (hne : p ≠ q) :
    swap p q + swap q p = 0 ∧ win p q + win q p < 0 := by
  have h : swap p q + swap q p = 0 := by unfold swap; ring
  exact ⟨h, by linarith [strict p q hp hq hne, strict q p hq hp (Ne.symm hne)]⟩

#print axioms bound
#print axioms strict
#print axioms sameTarget
end Mixture
