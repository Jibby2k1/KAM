import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace TemporalSwap

def joint (s₀ s₁ t₀ t₁ : ℝ) : ℝ := max (s₀ + t₀) (s₁ + t₁)

def separate (s₀ s₁ t₀ t₁ : ℝ) : ℝ := max s₀ s₁ + max t₀ t₁

theorem independent_does_not_see_swap (s₀ s₁ t₀ t₁ : ℝ) :
    separate s₀ s₁ t₀ t₁ = separate s₀ s₁ t₁ t₀ := by
  simp only [separate, max_comm t₀ t₁]

-- A then B in both coordinates gives the same joint maximum. Exchanging
-- only the date coordinate removes precisely the smaller advantage.
theorem aligned_to_crossed_gap (s₀ s₁ t₀ t₁ : ℝ) (hs : s₁ ≤ s₀) (ht : t₁ ≤ t₀) :
    joint s₀ s₁ t₀ t₁ - joint s₀ s₁ t₁ t₀ = min (s₀-s₁) (t₀-t₁) := by
  unfold joint
  rw [max_eq_left (add_le_add hs ht)]
  rcases le_total (s₀ + t₁) (s₁ + t₀) with h | h
  · rw [max_eq_right h, min_eq_left (by linarith)]
    linarith
  · rw [max_eq_left h, min_eq_right (by linarith)]
    linarith

theorem competitor_between_scores_reverses_rank
    (s₀ s₁ t₀ t₁ c : ℝ) (hs : s₁ ≤ s₀) (ht : t₁ ≤ t₀)
    (aboveCrossed : joint s₀ s₁ t₀ t₁ - min (s₀-s₁) (t₀-t₁) < c)
    (belowAligned : c < joint s₀ s₁ t₀ t₁) :
    joint s₀ s₁ t₁ t₀ < c ∧ c < joint s₀ s₁ t₀ t₁ := by
  have d := aligned_to_crossed_gap s₀ s₁ t₀ t₁ hs ht
  exact ⟨by linarith, belowAligned⟩

end TemporalSwap

#print axioms TemporalSwap.independent_does_not_see_swap
#print axioms TemporalSwap.aligned_to_crossed_gap
#print axioms TemporalSwap.competitor_between_scores_reverses_rank
