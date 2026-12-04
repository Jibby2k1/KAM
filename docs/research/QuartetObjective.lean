import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
## Objectives on a complete balanced quartet

For raw scores with the sign convention in `QuartetMargin.lean`, the
gold-oriented margins have mean equal to the mixed coefficient. Their
quadratic loss separates the mean and the other three Walsh coefficients.
The finite midpoint argument below applies to any midpoint-convex scalar
loss, with a strict equality characterization.
-/

namespace KAM.QuartetObjective

noncomputable section

structure FourMargins where
  pp : ℝ
  pn : ℝ
  np : ℝ
  nn : ℝ

def FourMargins.mean (q : FourMargins) : ℝ :=
  (q.pp + q.pn + q.np + q.nn) / 4

def FourMargins.lossMean (q : FourMargins) (loss : ℝ → ℝ) : ℝ :=
  (loss q.pp + loss q.pn + loss q.np + loss q.nn) / 4

def FourMargins.allEqual (q : FourMargins) : Prop :=
  q.pp = q.pn ∧ q.pp = q.np ∧ q.pp = q.nn

/-- Values of `-(a*b) * (c + r*a + s*b - t*a*b)` on `(++,+-,-+,--)`. -/
def signed (c r s t : ℝ) : FourMargins :=
  ⟨t - c - r - s, t + c + r - s, t + c - r + s, t - c + r + s⟩

theorem mean_signed (c r s t : ℝ) : (signed c r s t).mean = t := by
  unfold FourMargins.mean signed
  ring

/-- Exact quadratic risk about any scalar target, including the variance
case `target = t`. Each of the four corners has weight one quarter. -/
theorem mean_squared_loss (c r s t target : ℝ) :
    (signed c r s t).lossMean (fun value => (value - target) ^ 2) =
      (t - target) ^ 2 + c ^ 2 + r ^ 2 + s ^ 2 := by
  unfold FourMargins.lossMean signed
  ring

def midpoint (x y : ℝ) : ℝ := (x + y) / 2

def midpointGap (loss : ℝ → ℝ) (x y : ℝ) : ℝ :=
  midpoint (loss x) (loss y) - loss (midpoint x y)

private theorem midpoint_self (x : ℝ) : midpoint x x = x := by
  unfold midpoint
  ring

/-- The total Jensen gap is the average of two pair gaps plus the gap
between the means of those pairs. -/
theorem jensen_gap_decomposition (q : FourMargins) (loss : ℝ → ℝ) :
    q.lossMean loss - loss q.mean =
      midpoint (midpointGap loss q.pp q.pn) (midpointGap loss q.np q.nn) +
        midpointGap loss (midpoint q.pp q.pn) (midpoint q.np q.nn) := by
  have mean_pairing : q.mean = midpoint (midpoint q.pp q.pn) (midpoint q.np q.nn) := by
    unfold FourMargins.mean midpoint
    ring
  rw [mean_pairing]
  unfold FourMargins.lossMean midpointGap
  unfold midpoint
  ring

/-- Jensen's inequality for four equally weighted values requires only
midpoint convexity and no continuity hypothesis. -/
theorem midpoint_jensen_four (q : FourMargins) (loss : ℝ → ℝ)
    (convex : ∀ x y : ℝ, loss (midpoint x y) ≤ midpoint (loss x) (loss y)) :
    loss q.mean ≤ q.lossMean loss := by
  have nonnegative (x y : ℝ) : 0 ≤ midpointGap loss x y := sub_nonneg.mpr (convex x y)
  apply sub_nonneg.mp
  rw [jensen_gap_decomposition]
  have pairs : 0 ≤ midpoint (midpointGap loss q.pp q.pn) (midpointGap loss q.np q.nn) := by
    unfold midpoint
    linarith [nonnegative q.pp q.pn, nonnegative q.np q.nn]
  exact add_nonneg pairs (nonnegative (midpoint q.pp q.pn) (midpoint q.np q.nn))

/-- Under strict midpoint convexity, equality forces all four values to
coincide. The result uses only the three midpoint comparisons. -/
theorem strict_midpoint_jensen_four_eq_iff (q : FourMargins) (loss : ℝ → ℝ)
    (strict : ∀ x y : ℝ, x ≠ y → loss (midpoint x y) < midpoint (loss x) (loss y)) :
    q.lossMean loss = loss q.mean ↔ q.allEqual := by
  have gap_zero (x y : ℝ) : midpointGap loss x y = 0 ↔ x = y := by
    constructor
    · intro h
      by_contra different
      have positive : 0 < midpointGap loss x y := sub_pos.mpr (strict x y different)
      exact (ne_of_gt positive) h
    · rintro rfl
      rw [midpointGap, midpoint_self, midpoint_self, sub_self]
  have nonnegative (x y : ℝ) : 0 ≤ midpointGap loss x y := by
    by_cases same : x = y
    · exact le_of_eq ((gap_zero x y).mpr same).symm
    · exact (sub_pos.mpr (strict x y same)).le
  constructor
  · intro equality
    have zero := sub_eq_zero.mpr equality
    rw [jensen_gap_decomposition] at zero
    unfold midpoint at zero
    have left := nonnegative q.pp q.pn
    have right := nonnegative q.np q.nn
    have outer := nonnegative (midpoint q.pp q.pn) (midpoint q.np q.nn)
    unfold midpoint at outer
    have first : q.pp = q.pn := (gap_zero q.pp q.pn).mp (by linarith)
    have second : q.np = q.nn := (gap_zero q.np q.nn).mp (by linarith)
    have centers : midpoint q.pp q.pn = midpoint q.np q.nn := by
      apply (gap_zero _ _).mp
      unfold midpoint
      linarith
    rw [← first, ← second, midpoint_self, midpoint_self] at centers
    exact ⟨first, centers, centers.trans second⟩
  · rintro ⟨first, third, fourth⟩
    apply sub_eq_zero.mp
    rw [jensen_gap_decomposition, ← first, ← third, ← fourth]
    simp [midpointGap, midpoint_self]

/-- At a fixed mixed coefficient, scalar midpoint-convex loss across the
quartet is bounded below by loss at that coefficient. -/
theorem quartet_midpoint_loss_bound (c r s t : ℝ) (loss : ℝ → ℝ)
    (convex : ∀ x y : ℝ, loss (midpoint x y) ≤ midpoint (loss x) (loss y)) :
    loss t ≤ (signed c r s t).lossMean loss := by
  simpa only [mean_signed] using midpoint_jensen_four (signed c r s t) loss convex

/-- A strictly midpoint-convex loss reaches the fixed-interaction bound
exactly when all three other Walsh coefficients vanish. -/
theorem strict_quartet_loss_eq_iff (c r s t : ℝ) (loss : ℝ → ℝ)
    (strict : ∀ x y : ℝ, x ≠ y → loss (midpoint x y) < midpoint (loss x) (loss y)) :
    (signed c r s t).lossMean loss = loss t ↔ c = 0 ∧ r = 0 ∧ s = 0 := by
  have equality := strict_midpoint_jensen_four_eq_iff (signed c r s t) loss strict
  rw [mean_signed] at equality
  rw [equality]
  simp only [FourMargins.allEqual, signed]
  constructor
  · rintro ⟨first, third, fourth⟩
    exact ⟨by linarith, by linarith, by linarith⟩
  · rintro ⟨rfl, rfl, rfl⟩
    simp

#print axioms mean_signed
#print axioms mean_squared_loss
#print axioms jensen_gap_decomposition
#print axioms midpoint_jensen_four
#print axioms strict_midpoint_jensen_four_eq_iff
#print axioms quartet_midpoint_loss_bound
#print axioms strict_quartet_loss_eq_iff

end

end KAM.QuartetObjective
