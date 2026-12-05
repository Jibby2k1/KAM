import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SignedReliability

def crossed {I J : Type*} (f : I → J → ℝ) (i₀ i₁ : I) (j₀ j₁ : J) : ℝ :=
  f i₁ j₁ - f i₁ j₀ - f i₀ j₁ + f i₀ j₀

theorem additive_contrast {I J : Type*} (a : I → ℝ) (b : J → ℝ)
    (i₀ i₁ : I) (j₀ j₁ : J) :
    crossed (fun i j => a i + b j) i₀ i₁ j₀ j₁ = 0 := by
  unfold crossed
  ring

theorem signed_contrast (r₀ r₁ : ℝ) :
    crossed (fun s r : ℝ => s * r) (-1) 1 r₀ r₁ = 2 * (r₁ - r₀) := by
  unfold crossed
  ring

/-- An additive log-odds rule with worst-case error at most ε on this 2×2
panel requires a tolerance of at least half the reliability-logit gap. -/
theorem additive_fit_error (a b : ℝ → ℝ) (r₀ r₁ ε : ℝ)
    (e₀₀ : |a (-1) + b r₀ - (-1) * r₀| ≤ ε)
    (e₀₁ : |a (-1) + b r₁ - (-1) * r₁| ≤ ε)
    (e₁₀ : |a 1 + b r₀ - 1 * r₀| ≤ ε)
    (e₁₁ : |a 1 + b r₁ - 1 * r₁| ≤ ε) :
    r₁ - r₀ ≤ 2 * ε := by
  have t₀₀ := (abs_le.mp e₀₀).1
  have t₀₁ := (abs_le.mp e₀₁).2
  have t₁₀ := (abs_le.mp e₁₀).2
  have t₁₁ := (abs_le.mp e₁₁).1
  linarith only [t₀₀, t₀₁, t₁₀, t₁₁]

/-- The lower bound is attained by using mean signed confidence. -/
theorem midpoint_fit (r₀ r₁ : ℝ) (rise : r₀ ≤ r₁) (s : ℝ)
    (hs : |s| = 1) (r : ℝ) (hr : r = r₀ ∨ r = r₁) :
    |s * ((r₀ + r₁) / 2) - s * r| = (r₁ - r₀) / 2 := by
  rw [show s * ((r₀ + r₁) / 2) - s * r = s * ((r₀ + r₁) / 2 - r) by ring,
      abs_mul, hs, one_mul]
  rcases hr with h | h
  · rw [h, abs_of_nonneg (by linarith)]
    ring
  · rw [h, abs_of_nonpos (by linarith)]
    ring

end SignedReliability

#print axioms SignedReliability.additive_contrast
#print axioms SignedReliability.signed_contrast
#print axioms SignedReliability.additive_fit_error
#print axioms SignedReliability.midpoint_fit
