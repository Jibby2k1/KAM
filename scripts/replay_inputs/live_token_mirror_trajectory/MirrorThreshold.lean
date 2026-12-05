import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.MirrorThreshold

noncomputable section

def center (first second : ℝ) : ℝ := (first + second) / 2

def halfGap (first second : ℝ) : ℝ := |first - second| / 2

theorem weakest_margin (first second : ℝ) :
    min first second = center first second - halfGap first second := by
  unfold center halfGap
  rcases le_total first second with h | h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

theorem strict_iff (first second : ℝ) :
    (0 < first ∧ 0 < second) ↔ halfGap first second < center first second := by
  calc
    (0 < first ∧ 0 < second) ↔ 0 < min first second := lt_min_iff.symm
    _ ↔ halfGap first second < center first second := by rw [weakest_margin, sub_pos]

def passes (c g : ℝ) : ℝ := if g < c then 1 else 0

def centerShare (c₀ g₀ c₁ g₁ : ℝ) : ℝ :=
  ((passes c₁ g₀ - passes c₀ g₀) + (passes c₁ g₁ - passes c₀ g₁)) / 2

def gapShare (c₀ g₀ c₁ g₁ : ℝ) : ℝ :=
  ((passes c₀ g₁ - passes c₀ g₀) + (passes c₁ g₁ - passes c₁ g₀)) / 2

theorem shares_sum (c₀ g₀ c₁ g₁ : ℝ) :
    centerShare c₀ g₀ c₁ g₁ + gapShare c₀ g₀ c₁ g₁ = passes c₁ g₁ - passes c₀ g₀ := by
  unfold centerShare gapShare
  ring

theorem passes_monotone_center {c₀ c₁ g : ℝ} (h : c₀ ≤ c₁) :
    passes c₀ g ≤ passes c₁ g := by
  unfold passes
  by_cases h₀ : g < c₀
  · simp [h₀, lt_of_lt_of_le h₀ h]
  · by_cases h₁ : g < c₁ <;> simp [h₀, h₁]

theorem passes_antitone_gap {c g₀ g₁ : ℝ} (h : g₁ ≤ g₀) :
    passes c g₀ ≤ passes c g₁ := by
  unfold passes
  by_cases h₀ : g₀ < c
  · simp [h₀, lt_of_le_of_lt h h₀]
  · by_cases h₁ : g₁ < c <;> simp [h₀, h₁]

theorem decrease_has_opposed_terms {c₀ g₀ c₁ g₁ : ℝ}
    (hc : c₁ ≤ c₀) (hg : g₁ ≤ g₀) :
    centerShare c₀ g₀ c₁ g₁ ≤ 0 ∧ 0 ≤ gapShare c₀ g₀ c₁ g₁ := by
  have hc₀ := passes_monotone_center (g := g₀) hc
  have hc₁ := passes_monotone_center (g := g₁) hc
  have hg₀ := passes_antitone_gap (c := c₀) hg
  have hg₁ := passes_antitone_gap (c := c₁) hg
  unfold centerShare gapShare
  constructor <;> linarith

end

end KAM.MirrorThreshold

#print axioms KAM.MirrorThreshold.weakest_margin
#print axioms KAM.MirrorThreshold.strict_iff
#print axioms KAM.MirrorThreshold.shares_sum
#print axioms KAM.MirrorThreshold.decrease_has_opposed_terms
