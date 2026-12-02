import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Decoupled decay in anchored affine-head coordinates

A single output is sufficient. The scalars s and s₀ are the current and
initial slope vectors dotted with the current center. Arithmetic is real.
-/

namespace KAM.AffineHeadDecay

def decodedDecay (a c s s₀ : ℝ) : ℝ :=
  a * (c + s - s₀) - (a * s - s₀)

def injectedBias (a : ℝ) (projection : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => a * injectedBias a projection t + (1 - a) * projection t

theorem anchored_decay_has_effective_bias_forcing (a c s s₀ : ℝ) :
    decodedDecay a c s s₀ = a * c + (1 - a) * s₀ := by
  unfold decodedDecay
  ring

theorem compensate_coordinate_bias_to_restore_effective_decay (a c s s₀ : ℝ) :
    (a * (c + s - s₀) - (1 - a) * s₀) - (a * s - s₀) = a * c := by
  ring

theorem effective_bias_forcing_vanishes_exactly (a c s s₀ : ℝ) :
    decodedDecay a c s s₀ = a * c ↔ a = 1 ∨ s₀ = 0 := by
  rw [anchored_decay_has_effective_bias_forcing, add_eq_left, mul_eq_zero, sub_eq_zero, eq_comm (a := 1)]

theorem translated_steps_have_the_same_forcing (a c s s₀ u v : ℝ) :
    (a * (c + s - s₀) + v) - (a * s + u - s₀) =
      a * c + v - u + (1 - a) * s₀ := by
  ring

theorem accumulated_forcing_bound (a R : ℝ) (ha₀ : 0 ≤ a) (ha₁ : a ≤ 1)
    (projection : ℕ → ℝ) (hp : ∀ t, |projection t| ≤ R) (t : ℕ) :
    |injectedBias a projection t| ≤ (1 - a^t) * R := by
  induction t with
  | zero => simp [injectedBias]
  | succ t ih =>
    rw [injectedBias]
    calc
      |a * injectedBias a projection t + (1 - a) * projection t| ≤
        |a * injectedBias a projection t| + |(1 - a) * projection t| := abs_add_le ..
      _ = a * |injectedBias a projection t| + (1 - a) * |projection t| := by
        rw [abs_mul, abs_mul, abs_of_nonneg ha₀, abs_of_nonneg (sub_nonneg.mpr ha₁)]
      _ ≤ a * ((1 - a^t) * R) + (1 - a) * R :=
        add_le_add (mul_le_mul_of_nonneg_left ih ha₀)
          (mul_le_mul_of_nonneg_left (hp t) (sub_nonneg.mpr ha₁))
      _ = (1 - a^(t + 1)) * R := by
        rw [pow_succ]
        ring

theorem constant_anchor_attains_geometric_coefficient (a R : ℝ) (t : ℕ) :
    injectedBias a (fun _ => R) t = (1 - a^t) * R := by
  induction t with
  | zero => simp [injectedBias]
  | succ t ih =>
    rw [injectedBias, ih, pow_succ]
    ring

end KAM.AffineHeadDecay
