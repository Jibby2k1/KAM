import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Exact square-root form of the angular cap acceptance test.

The kernel receives normalized radii and a normalized absolute dot. Its
two trigonometric constants depend only on the fixed tolerance. The equivalence
is a statement over the reals, with an explicit monotone-sine guard.
-/

noncomputable section

namespace KAM.AlgebraicAngularGuard

def capSum (r s : ℝ) : ℝ := Real.arcsin r + Real.arcsin s

def complement (r : ℝ) : ℝ := Real.sqrt (1-r^2)

def capSine (r s : ℝ) : ℝ := r * complement s + complement r * s

def capCosine (r s : ℝ) : ℝ := complement r * complement s - r*s

def toleranceThreshold (r s tol : ℝ) : ℝ :=
  capSine r s * Real.cos tol + capCosine r s * Real.sin tol

def algebraicAccept (r s c tol : ℝ) : Prop :=
  Real.sin tol < capCosine r s ∧ toleranceThreshold r s tol < c

/-- The sum of the two cap angles stays on the full decreasing branch of cosine. -/
theorem cap_sum_range (r s : ℝ) (rNonneg : 0 ≤ r) (sNonneg : 0 ≤ s)
    (rBelowOne : r < 1) (sBelowOne : s < 1) :
    0 ≤ capSum r s ∧ capSum r s < Real.pi := by
  unfold capSum
  have total := add_lt_add (Real.arcsin_lt_pi_div_two.2 rBelowOne)
    (Real.arcsin_lt_pi_div_two.2 sBelowOne)
  exact ⟨add_nonneg (Real.arcsin_nonneg.2 rNonneg) (Real.arcsin_nonneg.2 sNonneg), by linarith only [total]⟩

theorem cap_sine_exact (r s : ℝ) (rNonneg : 0 ≤ r) (sNonneg : 0 ≤ s)
    (rBelowOne : r < 1) (sBelowOne : s < 1) :
    Real.sin (capSum r s) = capSine r s := by
  rw [capSum, Real.sin_add, Real.sin_arcsin (by linarith only [rNonneg]) rBelowOne.le,
    Real.sin_arcsin (by linarith only [sNonneg]) sBelowOne.le, Real.cos_arcsin, Real.cos_arcsin]
  rfl

theorem cap_cosine_exact (r s : ℝ) (rNonneg : 0 ≤ r) (sNonneg : 0 ≤ s)
    (rBelowOne : r < 1) (sBelowOne : s < 1) :
    Real.cos (capSum r s) = capCosine r s := by
  rw [capSum, Real.cos_add, Real.sin_arcsin (by linarith only [rNonneg]) rBelowOne.le,
    Real.sin_arcsin (by linarith only [sNonneg]) sBelowOne.le, Real.cos_arcsin, Real.cos_arcsin]
  rfl

theorem tolerance_threshold_exact (r s tol : ℝ) (rNonneg : 0 ≤ r) (sNonneg : 0 ≤ s)
    (rBelowOne : r < 1) (sBelowOne : s < 1) :
    Real.sin (capSum r s + tol) = toleranceThreshold r s tol := by
  rw [Real.sin_add, cap_sine_exact r s rNonneg sNonneg rBelowOne sBelowOne,
    cap_cosine_exact r s rNonneg sNonneg rBelowOne sBelowOne]
  rfl

/-- The cosine comparison is exactly the strict principal-branch guard,
including positive angular tolerance. -/
theorem cosine_guard_iff_acute (r s tol : ℝ) (rNonneg : 0 ≤ r) (sNonneg : 0 ≤ s)
    (rBelowOne : r < 1) (sBelowOne : s < 1)
    (tolNonneg : 0 ≤ tol) (tolAtMostRight : tol ≤ Real.pi/2) :
    Real.sin tol < capCosine r s ↔ capSum r s + tol < Real.pi/2 := by
  obtain ⟨sumNonneg, sumBelowPi⟩ := cap_sum_range r s rNonneg sNonneg rBelowOne sBelowOne
  have complementNonneg : 0 ≤ Real.pi/2 - tol := sub_nonneg.mpr tolAtMostRight
  have complementAtMostPi : Real.pi/2 - tol ≤ Real.pi := by linarith only [tolNonneg, Real.pi_pos]
  rw [← cap_cosine_exact r s rNonneg sNonneg rBelowOne sBelowOne, ← Real.cos_pi_div_two_sub]
  constructor
  · intro comparison
    by_contra! notAcute
    have reverse : Real.pi/2 - tol ≤ capSum r s := by linarith only [notAcute]
    exact (not_lt_of_ge (Real.cos_le_cos_of_nonneg_of_le_pi complementNonneg sumBelowPi.le reverse))
      comparison
  · intro acute
    have forward : capSum r s < Real.pi/2 - tol := by linarith only [acute]
    exact Real.cos_lt_cos_of_nonneg_of_le_pi sumNonneg complementAtMostPi forward

/-- On the guarded sine branch the threshold exactly tests the arcsine gap. -/
theorem threshold_iff_arcsine_gap_on_acute_branch (r s c tol : ℝ)
    (rNonneg : 0 ≤ r) (sNonneg : 0 ≤ s) (rBelowOne : r < 1) (sBelowOne : s < 1)
    (cNonneg : 0 ≤ c) (cAtMostOne : c ≤ 1) (tolNonneg : 0 ≤ tol)
    (acute : capSum r s + tol < Real.pi/2) :
    toleranceThreshold r s tol < c ↔ tol < Real.arcsin c - Real.arcsin r - Real.arcsin s := by
  have sumNonneg := (cap_sum_range r s rNonneg sNonneg rBelowOne sBelowOne).1
  have sumInDomain : capSum r s + tol ∈ Set.Icc (-(Real.pi/2)) (Real.pi/2) :=
    ⟨by linarith only [sumNonneg, tolNonneg, Real.pi_pos], acute.le⟩
  have comparison := Real.strictMonoOn_sin.lt_iff_lt sumInDomain (Real.arcsin_mem_Icc c)
  rw [Real.sin_arcsin (by linarith only [cNonneg]) cAtMostOne,
    tolerance_threshold_exact r s tol rNonneg sNonneg rBelowOne sBelowOne] at comparison
  rw [comparison]
  unfold capSum
  exact ⟨by intro h; linarith only [h], by intro h; linarith only [h]⟩

/-- The square-root kernel and the original arcsine test make the same
strict decision throughout the declared exact-real input domain. -/
theorem algebraic_accept_iff_arcsine_gap (r s c tol : ℝ)
    (rNonneg : 0 ≤ r) (sNonneg : 0 ≤ s) (rBelowOne : r < 1) (sBelowOne : s < 1)
    (cNonneg : 0 ≤ c) (cAtMostOne : c ≤ 1)
    (tolNonneg : 0 ≤ tol) (tolAtMostRight : tol ≤ Real.pi/2) :
    algebraicAccept r s c tol ↔ tol < Real.arcsin c - Real.arcsin r - Real.arcsin s := by
  have guard := cosine_guard_iff_acute r s tol rNonneg sNonneg rBelowOne sBelowOne tolNonneg tolAtMostRight
  unfold algebraicAccept
  constructor
  · rintro ⟨passedGuard, passedThreshold⟩
    exact (threshold_iff_arcsine_gap_on_acute_branch r s c tol rNonneg sNonneg rBelowOne sBelowOne
      cNonneg cAtMostOne tolNonneg (guard.1 passedGuard)).1 passedThreshold
  · intro gap
    have acute : capSum r s + tol < Real.pi/2 := by
      unfold capSum
      linarith only [gap, Real.arcsin_le_pi_div_two c]
    exact ⟨guard.2 acute, (threshold_iff_arcsine_gap_on_acute_branch r s c tol rNonneg sNonneg
      rBelowOne sBelowOne cNonneg cAtMostOne tolNonneg acute).2 gap⟩

/-- At cap angles of pi/3 the sine comparison alone can pass,
even though the strict arcsine gap fails. -/
theorem unguarded_sine_can_pass_after_right_angle :
    ∃ r : ℝ, 0 ≤ r ∧ r < 1 ∧
      toleranceThreshold r r 0 < 1 ∧
      ¬ (0 < Real.arcsin 1 - Real.arcsin r - Real.arcsin r) := by
  let θ := Real.pi/3
  let r := Real.sin θ
  have θNonneg : 0 ≤ θ := by dsimp [θ]; linarith only [Real.pi_pos]
  have θBelowRight : θ < Real.pi/2 := by dsimp [θ]; linarith only [Real.pi_pos]
  have θLower : -(Real.pi/2) ≤ θ := by linarith only [θNonneg, Real.pi_pos]
  have sineNonneg : 0 ≤ r := Real.sin_nonneg_of_nonneg_of_le_pi θNonneg
    (by linarith only [θBelowRight, Real.pi_pos])
  have arc : Real.arcsin r = θ := Real.arcsin_sin θLower θBelowRight.le
  have sineBelow : r < 1 := Real.arcsin_lt_pi_div_two.1 (by rw [arc]; exact θBelowRight)
  have angularSum : capSum r r = θ + θ := by simp only [capSum, arc]
  have supplement : Real.pi - (θ + θ) = θ := by unfold θ; ring
  have sine : Real.sin (capSum r r) = r := by
    rw [angularSum, ← Real.sin_pi_sub, supplement]
  refine ⟨r, sineNonneg, sineBelow, ?_, ?_⟩
  · rw [← tolerance_threshold_exact r r 0 sineNonneg sineNonneg sineBelow sineBelow, add_zero, sine]
    exact sineBelow
  · rw [Real.arcsin_one, arc]
    unfold θ
    linarith only [Real.pi_pos]

end KAM.AlgebraicAngularGuard
