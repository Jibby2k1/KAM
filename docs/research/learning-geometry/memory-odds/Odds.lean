import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Odds
open Real
theorem unnormalized (p q t : ℝ) (hp : 0 < p) (hq : 0 ≤ q) (ht : 0 ≤ t) :
    exp (log p + log (1 + t*q/p)) = p+t*q := by
  have h : 0 < 1 + t*q/p := by positivity
  rw [exp_add, exp_log hp, exp_log h]
  field_simp
theorem mixture (p q t : ℝ) (ht : 0 ≤ t) :
    (p+t*q)/(1+t) = (1-t/(1+t))*p + (t/(1+t))*q := by
  have h : 0 < 1+t := by linarith
  field_simp
  ring
theorem uniqueMultiplier (p q t k : ℝ) (hp : 0 < p) (he : p * k = p+t*q) :
    k = 1+t*q/p := by
  field_simp
  linarith
theorem noCommonMultiplier (p r q t k : ℝ) (hpr : p ≠ r) (hq : q ≠ 0) (ht : t ≠ 0)
    (hp : p*k = p+t*q) (hr : r*k = r+t*q) : False := by
  have x : (p-r)*(k-1)=0 := by linarith
  have y := (mul_eq_zero.mp x).resolve_left (sub_ne_zero.mpr hpr)
  have z : k=1 := by linarith
  rw [z] at hp
  exact mul_ne_zero ht hq (by linarith)
#print axioms unnormalized
#print axioms mixture
#print axioms uniqueMultiplier
#print axioms noCommonMultiplier
end Odds
