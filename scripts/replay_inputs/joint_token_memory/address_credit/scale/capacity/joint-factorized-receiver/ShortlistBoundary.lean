import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace ShortlistBoundary

/-- A perturbation can change the order only through its difference
between the two candidates. The common row offset cancels. -/
theorem stable_pair (hi lo deltaHi deltaLo offset : ℝ)
    (strictGap : deltaLo - deltaHi < hi - lo) :
    lo + offset + deltaLo < hi + offset + deltaHi := by
  linarith

/-- When every selected candidate starts strictly ahead of every excluded
candidate by more than twice the perturbation budget, the same shortlist
remains strictly separated. No geometry of the coordinates is assumed. -/
theorem stable_shortlist {ι : Type*} (selected : ι → Prop)
    (s perturb : ι → ℝ) (budget offset : ℝ)
    (bound : ∀ i, |perturb i| ≤ budget)
    (gap : ∀ i j, selected i → ¬ selected j → 2 * budget < s i - s j) :
    ∀ i j, selected i → ¬ selected j →
      s j + offset + perturb j < s i + offset + perturb i := by
  intro i j si sj
  have lower := (abs_le.mp (bound i)).1
  have upper := (abs_le.mp (bound j)).2
  exact stable_pair (s i) (s j) (perturb i) (perturb j) offset
    (by linarith [gap i j si sj])

/-- The factor of two is attained by opposing perturbations. At equality
the pair ties, and below it the previous ranking reverses. -/
theorem sharp_pair (hi lo budget : ℝ) :
    hi - budget ≤ lo + budget ↔ hi - lo ≤ 2 * budget := by
  constructor <;> intro h <;> linarith

/-- When the observed range is known, its midpoint is the optimal common
offset for bounding the remaining score drift in the uniform norm. -/
theorem radius_at_midpoint {lo hi x : ℝ} (low : lo ≤ x) (high : x ≤ hi) :
    |x - (lo + hi) / 2| ≤ (hi - lo) / 2 := by
  apply abs_le.mpr
  constructor <;> linarith

theorem radius_lower_bound {lo hi offset bound : ℝ} (low : |lo-offset| ≤ bound)
    (high : |hi-offset| ≤ bound) : (hi-lo) / 2 ≤ bound := by
  linarith [(abs_le.mp low).1, (abs_le.mp high).2]

#print axioms stable_pair
#print axioms stable_shortlist
#print axioms sharp_pair
#print axioms radius_at_midpoint
#print axioms radius_lower_bound

end ShortlistBoundary
