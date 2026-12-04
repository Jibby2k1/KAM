import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## Strict four-corner ranking

For two signed factors, the correct ranking sign is `-a*b`. The four
aligned scores decompose into a constant, two single-factor terms and a
mixed term. The mixed coefficient is the mean gold-oriented margin. The
smallest gold-oriented margin also depends on the three other coefficients.
-/

namespace KAM.QuartetMargin

def odds (c r s t a b : ℝ) : ℝ := c + r * a + s * b - t * a * b

def goldMargin (c r s t a b : ℝ) : ℝ := -(a * b) * odds c r s t a b

def weakestMargin (c r s t : ℝ) : ℝ :=
  min (min (goldMargin c r s t 1 1) (goldMargin c r s t (-1) (-1)))
    (min (goldMargin c r s t (-1) 1) (goldMargin c r s t 1 (-1)))

def StrictQuartet (c r s t : ℝ) : Prop :=
  ∀ a b : ℝ, (a = -1 ∨ a = 1) → (b = -1 ∨ b = 1) → 0 < goldMargin c r s t a b

private theorem min_reflected (u x : ℝ) : min (u - x) (u + x) = u - |x| := by
  by_cases hx : 0 ≤ x
  · rw [abs_of_nonneg hx, min_eq_left (by linarith : u - x ≤ u + x)]
  · rw [abs_of_neg (lt_of_not_ge hx), min_eq_right (by linarith : u + x ≤ u - x)]
    ring

private theorem min_sub_max (t u v : ℝ) : min (t - u) (t - v) = t - max u v := by
  rcases le_total u v with uv | vu
  · rw [max_eq_right uv, min_eq_right (by linarith : t - v ≤ t - u)]
  · rw [max_eq_left vu, min_eq_left (by linarith : t - u ≤ t - v)]

/-- The weakest corner subtracts the larger of the two main-effect penalties. -/
theorem weakest_margin_eq (c r s t : ℝ) :
    weakestMargin c r s t = t - max (c + |r + s|) (-c + |r - s|) := by
  have pp : goldMargin c r s t 1 1 = (t - c) - (r + s) := by
    unfold goldMargin odds
    ring
  have nn : goldMargin c r s t (-1) (-1) = (t - c) + (r + s) := by
    unfold goldMargin odds
    ring
  have np : goldMargin c r s t (-1) 1 = (t + c) - (r - s) := by
    unfold goldMargin odds
    ring
  have pn : goldMargin c r s t 1 (-1) = (t + c) + (r - s) := by
    unfold goldMargin odds
    ring
  rw [weakestMargin, pp, nn, np, pn, min_reflected, min_reflected]
  rw [show (t - c) - |r + s| = t - (c + |r + s|) by ring,
      show (t + c) - |r - s| = t - (-c + |r - s|) by ring, min_sub_max]

private theorem weakest_positive_iff (c r s t : ℝ) :
    StrictQuartet c r s t ↔ 0 < weakestMargin c r s t := by
  simp only [StrictQuartet, weakestMargin, lt_min_iff]
  constructor
  · intro h
    exact ⟨⟨h 1 1 (Or.inr rfl) (Or.inr rfl), h (-1) (-1) (Or.inl rfl) (Or.inl rfl)⟩,
           ⟨h (-1) 1 (Or.inl rfl) (Or.inr rfl), h 1 (-1) (Or.inr rfl) (Or.inl rfl)⟩⟩
  · rintro ⟨⟨pp, nn⟩, ⟨np, pn⟩⟩ a b ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> assumption

/-- All four must rank correctly, and any tie fails strict correctness. -/
theorem strict_quartet_iff (c r s t : ℝ) :
    StrictQuartet c r s t ↔ max (c + |r + s|) (-c + |r - s|) < t := by
  rw [weakest_positive_iff, weakest_margin_eq, sub_pos]

/-- The signed four-corner mean measures the mixed term exactly. -/
theorem mean_gold_margin_eq_interaction (c r s t : ℝ) :
    (goldMargin c r s t 1 1 + goldMargin c r s t 1 (-1) +
      goldMargin c r s t (-1) 1 + goldMargin c r s t (-1) (-1)) / 4 = t := by
  unfold goldMargin odds
  ring

structure Coefficients where
  intercept : ℝ
  first : ℝ
  second : ℝ
  interaction : ℝ

def Coefficients.score (w : Coefficients) (a b : ℝ) : ℝ :=
  odds w.intercept w.first w.second w.interaction a b

/-- Recover the Walsh coefficients with the sign convention `-t*a*b`. -/
noncomputable def walsh (pp pn np nn : ℝ) : Coefficients :=
  ⟨(pp + pn + np + nn) / 4, (pp + pn - np - nn) / 4,
   (pp - pn + np - nn) / 4, (pn + np - pp - nn) / 4⟩

/-- The margin condition applies to any four raw scores via their Walsh table. -/
theorem walsh_replays (pp pn np nn : ℝ) :
    let w := walsh pp pn np nn
    w.score 1 1 = pp ∧ w.score 1 (-1) = pn ∧
      w.score (-1) 1 = np ∧ w.score (-1) (-1) = nn := by
  dsimp [walsh, Coefficients.score, odds]
  exact ⟨by ring, by ring, by ring, by ring⟩

/-- With a positive mixed coefficient of one, main effects can still make one
corner negative while the other three remain strictly correct. -/
theorem positive_interaction_with_a_miss :
    (0 : ℝ) < 1 ∧
    goldMargin 0 (3 / 4) (3 / 4) 1 1 1 = -(1 / 2) ∧
    goldMargin 0 (3 / 4) (3 / 4) 1 1 (-1) = 1 ∧
    goldMargin 0 (3 / 4) (3 / 4) 1 (-1) 1 = 1 ∧
    goldMargin 0 (3 / 4) (3 / 4) 1 (-1) (-1) = 5 / 2 ∧
    ¬ StrictQuartet 0 (3 / 4) (3 / 4) 1 := by
  rw [strict_quartet_iff]
  norm_num [goldMargin, odds, max_def, abs_of_nonneg, abs_of_pos]

#print axioms weakest_margin_eq
#print axioms strict_quartet_iff
#print axioms mean_gold_margin_eq_interaction
#print axioms walsh_replays
#print axioms positive_interaction_with_a_miss

end KAM.QuartetMargin
