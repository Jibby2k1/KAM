import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

namespace NativeMixtureSafety

/-- A probability mixture preserves a fraction 1-a of the local
prediction even when the native evidence read gives the outcome zero. -/
theorem arithmetic_loss_bound (p r a : ℝ) (hp : 0 < p) (hr : 0 ≤ r)
    (ha : 0 ≤ a) (ha1 : a < 1) :
    Real.log p - Real.log ((1-a)*p+a*r) ≤ -Real.log (1-a) := by
  have coeff : 0 < 1-a := sub_pos.mpr ha1
  have positive : 0 < (1-a)*p := mul_pos coeff hp
  have lower : (1-a)*p ≤ (1-a)*p+a*r := le_add_of_nonneg_right (mul_nonneg ha hr)
  have bound := Real.log_le_log positive lower
  rw [Real.log_mul coeff.ne' hp.ne'] at bound
  linarith

/-- From a uniform binary local prediction, a half-logit blend
with odds e² : 1 has normalized first probability e/(1+e). -/
theorem half_geometric_binary (e : ℝ) (he : 0 < e) :
    let p := (1/2 : ℝ)
    let q := e^2/(1+e^2)
    Real.sqrt (p*q) / (Real.sqrt (p*q)+Real.sqrt (p*(1-q))) = e/(1+e) := by
  dsimp
  have hden : 0 < 1 + e^2 := by positivity
  have hp : 0 < (1/2 : ℝ)/(1+e^2) := div_pos (by norm_num) hden
  have first : (1/2 : ℝ) * (e^2/(1+e^2)) = e^2 * ((1/2 : ℝ)/(1+e^2)) := by
    ring
  have second : (1/2 : ℝ) * (1-e^2/(1+e^2)) = (1/2 : ℝ)/(1+e^2) := by
    field_simp [hden.ne']
    ring
  rw [first,second,Real.sqrt_mul (sq_nonneg e),Real.sqrt_sq he.le]
  have hs := Real.sqrt_pos.2 hp
  have hsum : e * Real.sqrt (1 / 2 / (1 + e ^ 2)) + Real.sqrt (1 / 2 / (1 + e ^ 2)) ≠ 0 :=
    ne_of_gt (add_pos (mul_pos he hs) hs)
  have hone : 1+e ≠ 0 := by positivity
  field_simp [hsum,hone]
  ring

theorem half_geometric_arbitrarily_small (e : ℝ) (he : 0 < e) :
    e/(1+e) < e := by
  apply (div_lt_iff₀ (by positivity : 0 < 1+e)).2
  nlinarith [sq_pos_of_pos he]

end NativeMixtureSafety

#print axioms NativeMixtureSafety.arithmetic_loss_bound
#print axioms NativeMixtureSafety.half_geometric_binary
#print axioms NativeMixtureSafety.half_geometric_arbitrarily_small
