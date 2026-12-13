import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Module
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Derivatives along simultaneous affine perturbations of one head row. -/
namespace RowJacobian
noncomputable section
variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

def weight (w c : ℝ) : ℝ := w + c*(1-w)
def tangent (w c u v : ℝ) : ℝ := (1-c)*u + (1-w)*v

def mix (p : ℝ) (x y : V) : V := y + p • (x-y)

def atZero (f : ℝ → V) (g : V) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, 0 < |t| → |t| < δ →
    ‖f t - f 0 - t • g‖ < ε*|t|

theorem cubic {f : ℝ → V} (g a b : V)
    (h : ∀ t : ℝ, f t - f 0 - t • g = t^2 • a + t^3 • b) : atZero f g := by
  intro ε he
  have hp : 0 < ‖a‖ + ‖b‖ + 1 := by linarith [norm_nonneg a, norm_nonneg b]
  refine ⟨min 1 (ε/(‖a‖+‖b‖+1)), lt_min zero_lt_one (div_pos he hp), ?_⟩
  intro t ht hδ
  obtain ⟨hm,hu⟩ := lt_min_iff.mp hδ
  have h₁ : |t| *(‖a‖+‖b‖) < ε := by linarith [(lt_div_iff₀ hp).mp hu]
  have h₂ := mul_le_of_le_one_left (norm_nonneg b) hm.le
  rw [h]
  apply lt_of_le_of_lt (norm_add_le _ _)
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_pow, abs_pow]
  linarith [mul_le_mul_of_nonneg_left h₂ (sq_nonneg |t|), mul_lt_mul_of_pos_right h₁ ht]

variable (w c u v : ℝ) (x y a b : V)

theorem weight_expansion (t : ℝ) :
    weight (w+t*u) (c+t*v) = weight w c + t*tangent w c u v - t^2*(u*v) := by
  unfold weight tangent
  ring

theorem stays_negative (hn : weight w c < 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ t : ℝ, |t| < δ → weight (w+t*u) (c+t*v) < 0 := by
  have hp : 0 < |tangent w c u v|+|u*v|+1 := by
    linarith [abs_nonneg (tangent w c u v), abs_nonneg (u*v)]
  refine ⟨min 1 (-weight w c/(|tangent w c u v|+|u*v|+1)),
    lt_min zero_lt_one (div_pos (neg_pos.mpr hn) hp), ?_⟩
  intro t hδ
  obtain ⟨hm,hu⟩ := lt_min_iff.mp hδ
  have h₁ := le_abs_self (t*tangent w c u v)
  rw [abs_mul] at h₁
  have h₂ := neg_le_abs (t^2*(u*v))
  rw [abs_mul, abs_pow] at h₂
  have h₃ : |t|^2 ≤ |t| := by
    rw [sq]
    exact mul_le_of_le_one_right (abs_nonneg t) hm.le
  rw [weight_expansion]
  linarith [(lt_div_iff₀ hp).mp hu, abs_nonneg t, mul_le_mul_of_nonneg_right h₃ (abs_nonneg (u*v))]

def push (w c u v : ℝ) (x y a b : V) : V :=
  b + tangent w c u v • (x-y) + weight w c • (a-b)

theorem signed_derivative :
    atZero (fun t => mix (weight (w+t*u) (c+t*v)) (x+t • a) (y+t • b))
      (push w c u v x y a b) := by
  apply cubic _ (tangent w c u v • (a-b) - (u*v) • (x-y)) (-(u*v) • (a-b))
  intro t
  simp only [zero_mul, zero_smul, add_zero, mix, push]
  rw [weight_expansion]
  module

theorem bounded_derivative (hn : weight w c < 0) :
    atZero (fun t => mix (max 0 (weight (w+t*u) (c+t*v))) (x+t • a) (y+t • b)) b := by
  intro ε he
  obtain ⟨δ,hδ,h⟩ := stays_negative w c u v hn
  refine ⟨δ,hδ,?_⟩
  intro t ht hm
  simp only [mix, zero_mul, zero_smul, add_zero, max_eq_left hn.le,
    max_eq_left (h t hm).le, add_sub_cancel_left, sub_self, norm_zero]
  exact mul_pos he ht

theorem pullback_difference (g : V →ₗ[ℝ] ℝ) :
    g (push w c u v x y a b) - g b =
    u*((1-c)*g (x-y)) + v*((1-w)*g (x-y)) +
    weight w c * g a - weight w c * g b := by
  simp only [push, tangent, map_add, map_smul, map_sub, smul_eq_mul]
  ring


theorem weight_only (g : V →ₗ[ℝ] ℝ) :
    g (push w c u v x y 0 0) = tangent w c u v * g (x-y) := by
  simp [push]

/- One shared upstream scalar t. Current value is 5t, earlier mean is t.
   Both objective values agree at 0 and their derivatives have opposite signs. -/
def signedLoss (t : ℝ) :=
    (mix (weight (1/10) (-2/3)) (5*t) t - 1)^2
def boundedLoss (t : ℝ) :=
    (mix (max 0 (weight (1/10) (-2/3))) (5*t) t - 1)^2

theorem counter_outputs (t : ℝ) :
    mix (weight (1/10) (-2/3)) (5*t) t = -t ∧
    mix (max 0 (weight (1/10) (-2/3))) (5*t) t = t := by
  have hn : weight (1/10) (-2/3) < 0 := by unfold weight; norm_num
  rw [max_eq_left hn.le]
  simp only [mix, weight, smul_eq_mul]
  constructor <;> ring

theorem counter_derivatives :
    atZero signedLoss 2 ∧ atZero boundedLoss (-2) := by
  constructor
  · apply cubic _ (1:ℝ) 0
    intro t
    unfold signedLoss
    rw [(counter_outputs t).1, (counter_outputs 0).1]
    simp only [smul_eq_mul]
    ring
  · apply cubic _ (1:ℝ) 0
    intro t
    unfold boundedLoss
    rw [(counter_outputs t).2, (counter_outputs 0).2]
    simp only [smul_eq_mul]
    ring

theorem surrogate_ascent (η : ℝ) (hη : 0 < η) :
    signedLoss 0 < signedLoss (0 - η*(-2)) ∧
    boundedLoss 0 < boundedLoss (0 - η*2) := by
  unfold signedLoss boundedLoss
  rw [(counter_outputs 0).1, (counter_outputs _).1,
      (counter_outputs 0).2, (counter_outputs _).2]
  constructor <;> nlinarith [sq_nonneg η]

end
end RowJacobian
#print axioms RowJacobian.cubic
#print axioms RowJacobian.weight_expansion
#print axioms RowJacobian.stays_negative
#print axioms RowJacobian.signed_derivative
#print axioms RowJacobian.bounded_derivative
#print axioms RowJacobian.pullback_difference
#print axioms RowJacobian.weight_only
#print axioms RowJacobian.counter_outputs
#print axioms RowJacobian.counter_derivatives
#print axioms RowJacobian.surrogate_ascent
