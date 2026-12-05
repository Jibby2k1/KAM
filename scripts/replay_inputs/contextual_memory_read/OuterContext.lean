import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace OuterContext

def outer {α : Type*} (document : List α) (cutoff near far : Nat) : List α :=
  (((document.take cutoff).reverse).drop near).take (far-near)

/-- Identical causal prefixes supply identical positional context to any encoder. -/
theorem encode_future_invariant {α β : Type*} (encode : List α → β)
    (past tail₁ tail₂ : List α) (cutoff near far : Nat) (h : cutoff ≤ past.length) :
    encode (outer (past ++ tail₁) cutoff near far) =
      encode (outer (past ++ tail₂) cutoff near far) := by
  simp only [outer, List.take_append_of_le_length h]

/-- Appending or replacing a recorded continuation cannot alter the key encoding. -/
theorem key_only_before_value {α : Type*} (past tail₁ tail₂ : List α)
    (value₁ value₂ : α) (near far : Nat) :
    outer (past ++ value₁ :: tail₁) past.length near far =
      outer (past ++ value₂ :: tail₂) past.length near far :=
  encode_future_invariant id past (value₁ :: tail₁) (value₂ :: tail₂)
    past.length near far (Nat.le_refl _)

/-- Positive gain orders normalized dots as their equivalent negative chord scores. -/
theorem positive_gain_reverses_chord (u v g : ℝ) (hg : 0 < g) :
    g*u < g*v ↔ 2-2*v < 2-2*u := by
  rw [mul_lt_mul_left hg]
  constructor <;> intro h <;> linarith

/-- Initial zero gain fixes the original score for all transformed projections. -/
theorem zero_gate_fixed (offset similarity : ℝ) : offset + 0*similarity = offset := by ring

/-- The logistic derivative is bounded above by one quarter. -/
theorem logistic_derivative_ceiling (s : ℝ) : s*(1-s) ≤ 1/4 := by
  nlinarith [sq_nonneg (s-1/2)]

/-- The scalar SiLU remainder once the logistic Lipschitz bound is supplied. -/
theorem half_linear_remainder (x s : ℝ) (h : |s-1/2| ≤ |x|/4) :
    |x*s-x/2| ≤ x^2/4 := by
  rw [show x*s-x/2 = x*(s-1/2) by ring, abs_mul]
  calc
    |x| * |s-1/2| ≤ |x| * (|x|/4) := mul_le_mul_of_nonneg_left h (abs_nonneg _)
    _ = x^2/4 := by rw [← sq_abs x]; ring

end OuterContext

#print axioms OuterContext.encode_future_invariant
#print axioms OuterContext.key_only_before_value
#print axioms OuterContext.positive_gain_reverses_chord
#print axioms OuterContext.zero_gate_fixed
#print axioms OuterContext.logistic_derivative_ceiling
#print axioms OuterContext.half_linear_remainder
