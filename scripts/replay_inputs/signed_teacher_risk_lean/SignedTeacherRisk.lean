import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace SignedTeacherRisk

noncomputable section

def sign (bit : Bool) : ℝ := if bit then 1 else -1

def meanBit (f : Bool → ℝ) : ℝ := (f false + f true) / 2

def meanCue (f : Bool → Bool → Bool → Bool → ℝ) : ℝ :=
  meanBit fun a => meanBit fun b => meanBit fun c => meanBit fun d => f a b c d

def target (u v : ℝ) (a b c d : Bool) : ℝ :=
  u * sign a * sign b + v * sign c * sign d

def affine (bias w x y z : ℝ) (a b c d : Bool) : ℝ :=
  bias + w * sign a + x * sign b + y * sign c + z * sign d

def risk (f g : Bool → Bool → Bool → Bool → ℝ) : ℝ :=
  meanCue fun a b c d => (f a b c d - g a b c d) ^ 2

theorem sign_centered : meanBit sign = 0 := by
  norm_num [meanBit, sign]

theorem target_centered (u v : ℝ) : meanCue (target u v) = 0 := by
  simp [meanCue, meanBit, target, sign]
  ring

theorem two_product_affine_risk (u v p q bias w x y z : ℝ) :
    risk (target u v) (fun a b c d => target p q a b c d + affine bias w x y z a b c d) =
      (u - p) ^ 2 + (v - q) ^ 2 + bias ^ 2 + w ^ 2 + x ^ 2 + y ^ 2 + z ^ 2 := by
  simp [risk, meanCue, meanBit, target, affine, sign]
  ring

theorem affine_risk (u v bias w x y z : ℝ) :
    risk (target u v) (affine bias w x y z) =
      u ^ 2 + v ^ 2 + bias ^ 2 + w ^ 2 + x ^ 2 + y ^ 2 + z ^ 2 := by
  simpa [target] using two_product_affine_risk u v 0 0 bias w x y z

theorem cue_free_risk (u v prediction : ℝ) :
    risk (target u v) (fun _ _ _ _ => prediction) = u ^ 2 + v ^ 2 + prediction ^ 2 := by
  have h : affine prediction 0 0 0 0 = fun _ _ _ _ => prediction := by
    funext a b c d
    simp [affine]
  simpa [h] using affine_risk u v prediction 0 0 0 0

theorem affine_risk_lower_bound (u v bias w x y z : ℝ) :
    u ^ 2 + v ^ 2 ≤ risk (target u v) (affine bias w x y z) := by
  rw [affine_risk]
  nlinarith [sq_nonneg bias, sq_nonneg w, sq_nonneg x, sq_nonneg y, sq_nonneg z]

theorem cue_free_risk_equal_iff (u v prediction : ℝ) :
    risk (target u v) (fun _ _ _ _ => prediction) = u ^ 2 + v ^ 2 ↔ prediction = 0 := by
  rw [cue_free_risk]
  constructor
  · intro h
    have hs : prediction ^ 2 = 0 := by linarith
    exact pow_eq_zero hs
  · intro h
    simp [h]

theorem affine_risk_equal_iff (u v bias w x y z : ℝ) :
    risk (target u v) (affine bias w x y z) = u ^ 2 + v ^ 2 ↔
      bias = 0 ∧ w = 0 ∧ x = 0 ∧ y = 0 ∧ z = 0 := by
  rw [affine_risk]
  constructor
  · intro h
    have hb : bias ^ 2 = 0 := by nlinarith [sq_nonneg w, sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hw : w ^ 2 = 0 := by nlinarith [sq_nonneg bias, sq_nonneg x, sq_nonneg y, sq_nonneg z]
    have hx : x ^ 2 = 0 := by nlinarith [sq_nonneg bias, sq_nonneg w, sq_nonneg y, sq_nonneg z]
    have hy : y ^ 2 = 0 := by nlinarith [sq_nonneg bias, sq_nonneg w, sq_nonneg x, sq_nonneg z]
    have hz : z ^ 2 = 0 := by nlinarith [sq_nonneg bias, sq_nonneg w, sq_nonneg x, sq_nonneg y]
    exact ⟨pow_eq_zero hb, pow_eq_zero hw, pow_eq_zero hx, pow_eq_zero hy, pow_eq_zero hz⟩
  · rintro ⟨rfl, rfl, rfl, rfl, rfl⟩
    ring

theorem conditional_last_cue_risk (u v prediction : ℝ) (a b c : Bool) :
    meanBit (fun d => (target u v a b c d - prediction) ^ 2) =
      (u * sign a * sign b - prediction) ^ 2 + v ^ 2 := by
  cases c <;> simp [meanBit, target, sign] <;> ring

theorem missing_last_cue_optimal (u v prediction : ℝ) (a b c : Bool) :
    v ^ 2 ≤ meanBit (fun d => (target u v a b c d - prediction) ^ 2) := by
  rw [conditional_last_cue_risk]
  linarith [sq_nonneg (u * sign a * sign b - prediction)]

theorem missing_last_cue_equal_iff (u v prediction : ℝ) (a b c : Bool) :
    meanBit (fun d => (target u v a b c d - prediction) ^ 2) = v ^ 2 ↔
      prediction = u * sign a * sign b := by
  rw [conditional_last_cue_risk]
  constructor
  · intro h
    have hs : (u * sign a * sign b - prediction) ^ 2 = 0 := by linarith
    linarith [pow_eq_zero hs]
  · intro h
    simp [h]

theorem missing_first_cue_risk (u v prediction : ℝ) (b c d : Bool) :
    meanBit (fun a => (target u v a b c d - prediction) ^ 2) =
      (v * sign c * sign d - prediction) ^ 2 + u ^ 2 := by
  cases b <;> simp [meanBit, target, sign] <;> ring

theorem product_capacity_sharp (u v : ℝ) :
    risk (target u v) (fun a b c d => target u v a b c d + affine 0 0 0 0 0 a b c d) = 0 := by
  rw [two_product_affine_risk]
  ring

theorem conditional_bias_exact (u v prediction : ℝ) :
    (target u v true true true true - prediction) ^ 2 = (u + v - prediction) ^ 2 := by
  norm_num [target, sign]

end

end SignedTeacherRisk
