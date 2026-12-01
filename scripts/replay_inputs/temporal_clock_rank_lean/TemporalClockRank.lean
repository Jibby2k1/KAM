import Mathlib.Tactic.Linarith
import Mathlib.Topology.Instances.Real.Lemmas

/-! Continuous score boundaries and discrete-grid certificates for exact issue-time selection. -/

namespace KAM.TemporalClockRank

theorem exists_close_left {a b d : ℝ} (ordered : a < b) (positive : 0 < d) :
    ∃ q : ℝ, a < q ∧ q < b ∧ dist q b < d := by
  let step := min ((b - a) / 2) (d / 2)
  have smallLeft : step ≤ (b - a) / 2 := min_le_left _ _
  have smallRight : step ≤ d / 2 := min_le_right _ _
  have stepPositive : 0 < step := lt_min (by linarith) (by linarith)
  refine ⟨b - step, by linarith, by linarith, ?_⟩
  rw [Real.dist_eq, show b - step - b = -step by linarith, abs_neg, abs_of_pos stepPositive]
  linarith

theorem exists_close_right {b d : ℝ} (positive : 0 < d) :
    ∃ q : ℝ, b < q ∧ dist q b < d := by
  refine ⟨b + d / 2, by linarith, ?_⟩
  rw [Real.dist_eq, show b + d / 2 - b = d / 2 by linarith,
    abs_of_pos (show 0 < d / 2 by linarith)]
  linarith

/-- The margin is later-minus-earlier. A strict order switch requires exact zero at the boundary. -/
theorem continuous_boundary_tie {a b : ℝ} {h : ℝ → ℝ}
    (ordered : a < b) (continuous : ContinuousAt h b)
    (older : ∀ q, a < q → q < b → h q < 0) (newer : ∀ q, b < q → 0 < h q) :
    h b = 0 := by
  apply le_antisymm
  · by_contra notNonpositive
    have positive : 0 < h b := lt_of_not_ge notNonpositive
    obtain ⟨d, hd, close⟩ := Metric.continuousAt_iff.mp continuous (h b) positive
    obtain ⟨q, aq, qb, near⟩ := exists_close_left ordered hd
    have controlled := abs_lt.mp (show |h q - h b| < h b from by
      simpa only [Real.dist_eq] using close near)
    linarith [controlled.1, older q aq qb]
  · by_contra notNonnegative
    have negative : h b < 0 := lt_of_not_ge notNonnegative
    obtain ⟨d, hd, close⟩ := Metric.continuousAt_iff.mp continuous (-h b) (by linarith)
    obtain ⟨q, bq, near⟩ := exists_close_right (b := b) hd
    have controlled := abs_lt.mp (show |h q - h b| < -h b from by
      simpa only [Real.dist_eq] using close near)
    linarith [controlled.2, newer q bq]

theorem arbitrarily_small_strict_margins {a b eps : ℝ} {h : ℝ → ℝ}
    (ordered : a < b) (continuous : ContinuousAt h b)
    (older : ∀ q, a < q → q < b → h q < 0) (newer : ∀ q, b < q → 0 < h q)
    (positive : 0 < eps) :
    (∃ q, a < q ∧ q < b ∧ -eps < h q ∧ h q < 0) ∧
    (∃ q, b < q ∧ 0 < h q ∧ h q < eps) := by
  have tie := continuous_boundary_tie ordered continuous older newer
  obtain ⟨d, hd, close⟩ := Metric.continuousAt_iff.mp continuous eps positive
  obtain ⟨x, ax, xb, nearX⟩ := exists_close_left ordered hd
  obtain ⟨y, by_, nearY⟩ := exists_close_right (b := b) hd
  have leftBound := abs_lt.mp (show |h x| < eps from by
    simpa only [Real.dist_eq, tie, sub_zero] using close nearX)
  have rightBound := abs_lt.mp (show |h y| < eps from by
    simpa only [Real.dist_eq, tie, sub_zero] using close nearY)
  exact ⟨⟨x, ax, xb, leftBound.1, older x ax xb⟩, ⟨y, by_, newer y by_, rightBound.2⟩⟩

theorem no_uniform_strict_margin {a b eps : ℝ} {h : ℝ → ℝ}
    (ordered : a < b) (continuous : ContinuousAt h b)
    (older : ∀ q, a < q → q < b → h q < 0) (newer : ∀ q, b < q → 0 < h q)
    (positive : 0 < eps) :
    ¬ ((∀ q, a < q → q < b → h q ≤ -eps) ∧ (∀ q, b < q → eps ≤ h q)) := by
  intro bound
  obtain ⟨q, aq, qb, small, _⟩ := (arbitrarily_small_strict_margins ordered continuous older newer positive).1
  exact (not_le_of_gt small) (bound.1 q aq qb)

theorem latest_on_tie {a b q : ℝ} {h : ℝ → ℝ}
    (ordered : a < b) (continuous : ContinuousAt h b)
    (older : ∀ q, a < q → q < b → h q < 0) (newer : ∀ q, b < q → 0 < h q)
    (pastEarliest : a < q) :
    (0 ≤ h q) ↔ b ≤ q := by
  constructor
  · intro nonnegative
    exact le_of_not_gt (fun before => (not_le_of_gt (older q pastEarliest before)) nonnegative)
  · intro reached
    rcases lt_or_eq_of_le reached with past | same
    · exact le_of_lt (newer q past)
    · rw [← same, continuous_boundary_tie ordered continuous older newer]

/-- None means no eligible row, false means earlier, true means later. -/
noncomputable def twoRowReference (a b q : ℝ) : Option Bool :=
  if a ≤ q then some (if b ≤ q then true else false) else none

/-- Handle absence and the earliest boundary explicitly before comparing both row scores. -/
noncomputable def guardedRank (a q : ℝ) (h : ℝ → ℝ) : Option Bool :=
  if q < a then none else if q = a then some false else some (if 0 ≤ h q then true else false)

theorem guarded_latest_on_tie_exact {a b q : ℝ} {h : ℝ → ℝ}
    (ordered : a < b) (continuous : ContinuousAt h b)
    (older : ∀ q, a < q → q < b → h q < 0) (newer : ∀ q, b < q → 0 < h q) :
    guardedRank a q h = twoRowReference a b q := by
  by_cases before : q < a
  · simp [guardedRank, twoRowReference, before, not_le.mpr before]
  by_cases earliest : q = a
  · subst q
    simp [guardedRank, twoRowReference, not_le_of_gt ordered]
  have past : a < q := lt_of_le_of_ne (le_of_not_gt before) (Ne.symm earliest)
  simp [guardedRank, twoRowReference, before, earliest, past.le,
    latest_on_tie ordered continuous older newer past]

theorem tied_margin_allows_both_error_signs {b eps : ℝ} {h : ℝ → ℝ}
    (tie : h b = 0) (positive : 0 < eps) :
    ∃ down up : ℝ, |down - h b| ≤ eps ∧ |up - h b| ≤ eps ∧ down < 0 ∧ 0 < up := by
  refine ⟨-eps, eps, ?_, ?_, by linarith, positive⟩
  · simp [tie, abs_of_pos positive]
  · simp [tie, abs_of_pos positive]

noncomputable def clockScore (penalty q t : ℝ) : ℝ :=
  t - penalty * max 0 (t - q)

theorem eligible_score (penalty : ℝ) {q t : ℝ} (eligible : t ≤ q) :
    clockScore penalty q t = t := by
  simp [clockScore, max_eq_left (sub_nonpos.mpr eligible)]

theorem eligible_order_gap (penalty : ℝ) {q x y : ℝ} (visibleX : x ≤ q) (visibleY : y ≤ q) :
    clockScore penalty q y - clockScore penalty q x = y - x := by
  rw [eligible_score penalty visibleY, eligible_score penalty visibleX]

theorem future_score_le {penalty q t delta bound : ℝ}
    (nonnegative : 0 ≤ penalty) (positive : 0 < delta)
    (tBound : t ≤ bound) (gridGap : delta ≤ t - q) :
    clockScore penalty q t ≤ bound - penalty * delta := by
  have gapPositive : 0 ≤ t - q := le_trans positive.le gridGap
  rw [clockScore, max_eq_right gapPositive]
  linarith [mul_le_mul_of_nonneg_left gridGap nonnegative]

theorem eligible_future_gap {penalty q x t delta bound : ℝ}
    (nonnegative : 0 ≤ penalty) (positive : 0 < delta)
    (visible : x ≤ q) (floor : 0 ≤ x) (tBound : t ≤ bound) (gridGap : delta ≤ t - q) :
    penalty * delta - bound ≤ clockScore penalty q x - clockScore penalty q t := by
  rw [eligible_score penalty visible]
  linarith [future_score_le nonnegative positive tBound gridGap]

/-- Positive minimum separation gives one uniform strict margin over both types of rivals. -/
theorem grid_gap {penalty q current rival delta bound : ℝ}
    (deltaPositive : 0 < delta) (strength : bound < penalty * delta)
    (visible : current ≤ q) (floor : 0 ≤ current)
    (rivalKind : (rival ≤ q ∧ delta ≤ current - rival) ∨
      (rival ≤ bound ∧ delta ≤ rival - q)) :
    0 < min delta (penalty * delta - bound) ∧
      min delta (penalty * delta - bound) ≤ clockScore penalty q current - clockScore penalty q rival := by
  refine ⟨lt_min deltaPositive (sub_pos.mpr strength), ?_⟩
  rcases rivalKind with ⟨eligible, olderGap⟩ | ⟨rivalBound, futureGap⟩
  · rw [eligible_order_gap penalty eligible visible]
    exact (min_le_left _ _).trans olderGap
  · have penaltyNonnegative : 0 ≤ penalty := by
      by_contra negative
      have afterQuery : q < rival := sub_pos.mp (deltaPositive.trans_le futureGap)
      have horizon : 0 ≤ bound := floor.trans (visible.trans (afterQuery.le.trans rivalBound))
      have product := mul_nonpos_of_nonpos_of_nonneg (le_of_lt (lt_of_not_ge negative)) deltaPositive.le
      exact (not_lt_of_ge product) (horizon.trans_lt strength)
    exact (min_le_right _ _).trans
      (eligible_future_gap penaltyNonnegative deltaPositive visible floor rivalBound futureGap)

theorem robust_grid_choice {penalty q current rival delta bound eps approxCurrent approxRival : ℝ}
    (deltaPositive : 0 < delta) (strength : bound < penalty * delta)
    (visible : current ≤ q) (floor : 0 ≤ current)
    (rivalKind : (rival ≤ q ∧ delta ≤ current - rival) ∨
      (rival ≤ bound ∧ delta ≤ rival - q))
    (room : 2 * eps < min delta (penalty * delta - bound))
    (currentError : |approxCurrent - clockScore penalty q current| ≤ eps)
    (rivalError : |approxRival - clockScore penalty q rival| ≤ eps) :
    approxRival < approxCurrent := by
  have margin := (grid_gap deltaPositive strength visible floor rivalKind).2
  linarith [(abs_le.mp currentError).1, (abs_le.mp rivalError).2]

/-- The uniform threshold is attained on a two-tick example with earlier time 0 and later time 2δ. -/
theorem two_tick_margin {penalty delta : ℝ} (positive : 0 < delta) :
    clockScore penalty delta 0 = 0 ∧
      clockScore penalty delta (2 * delta) = 2 * delta - penalty * delta := by
  refine ⟨eligible_score penalty positive.le, ?_⟩
  rw [clockScore, show 2 * delta - delta = delta by linarith, max_eq_right positive.le]

theorem two_tick_threshold_failure {penalty delta : ℝ} (positive : 0 < delta)
    (weak : penalty * delta ≤ 2 * delta) :
    clockScore penalty delta 0 ≤ clockScore penalty delta (2 * delta) := by
  obtain ⟨before, after⟩ := two_tick_margin (penalty := penalty) positive
  rw [before, after]
  linarith

theorem two_tick_threshold_tie {penalty delta : ℝ} (positive : 0 < delta)
    (edge : penalty * delta = 2 * delta) :
    clockScore penalty delta 0 = clockScore penalty delta (2 * delta) := by
  obtain ⟨before, after⟩ := two_tick_margin (penalty := penalty) positive
  rw [before, after, edge, sub_self]

theorem continuous_clockScore (penalty issue : ℝ) :
    Continuous (fun q => clockScore penalty q issue) := by
  unfold clockScore
  exact continuous_const.sub (continuous_const.mul (continuous_const.max (continuous_const.sub continuous_id)))

/-- A bounded continuous penalty still leaves an ineligible later record ahead near its issue. -/
theorem continuous_penalty_misranks_a_future {a b : ℝ} (ordered : a < b) (penalty : ℝ) :
    ∃ q, a < q ∧ q < b ∧ clockScore penalty q a < clockScore penalty q b := by
  let h : ℝ → ℝ := fun q => clockScore penalty q b - clockScore penalty q a
  have boundary : h b = b - a := eligible_order_gap penalty ordered.le le_rfl
  have continuous : ContinuousAt h b :=
    ((continuous_clockScore penalty b).sub (continuous_clockScore penalty a)).continuousAt
  obtain ⟨d, hd, close⟩ := Metric.continuousAt_iff.mp continuous (b - a) (sub_pos.mpr ordered)
  obtain ⟨q, aq, qb, near⟩ := exists_close_left ordered hd
  have bound := abs_lt.mp (show |h q - (b - a)| < b - a from by
    simpa only [Real.dist_eq, boundary] using close near)
  exact ⟨q, aq, qb, sub_pos.mp (show 0 < h q from by linarith [bound.1])⟩

end KAM.TemporalClockRank
