import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A stock-weighted quadratic score budget allows large finite rare-key edits. -/

namespace KAM.RareTail

noncomputable def rareProbability (p u v : ℝ) : ℝ :=
  p * Real.exp u / (p * Real.exp u + (1 - p) * Real.exp v)

noncomputable def stock (x : ℝ) : ℝ := 1 / (1 + x ^ 2)

noncomputable def tilt (x beta : ℝ) : ℝ :=
  rareProbability (stock x) (beta * x) (-(beta * x⁻¹))

noncomputable def complementOdds (x beta : ℝ) : ℝ :=
  x ^ 2 * Real.exp (-(beta * (x + x⁻¹)))

theorem stock_pos (x : ℝ) : 0 < stock x := by
  unfold stock
  positivity

theorem stock_lt_one {x : ℝ} (hx : 0 < x) : stock x < 1 := by
  unfold stock
  have h : 0 < x ^ 2 := by positivity
  exact (div_lt_iff₀ (by positivity)).mpr (by linarith only [h])

theorem stock_le_inv_square {x : ℝ} (hx : 0 < x) : stock x ≤ 1 / x ^ 2 := by
  exact div_le_div_of_nonneg_left zero_le_one (by positivity) (by linarith)

theorem centered_unit_rms_sq {x : ℝ} (hx : 0 < x) :
    stock x * x + (1 - stock x) * (-x⁻¹) = 0 ∧
    stock x * x ^ 2 + (1 - stock x) * (-x⁻¹) ^ 2 = 1 := by
  unfold stock
  have hden : 0 < 1 + x ^ 2 := by positivity
  constructor <;> field_simp <;> ring

theorem centered_scaled_rms_sq {x : ℝ} (hx : 0 < x) (beta : ℝ) :
    stock x * (beta * x) + (1 - stock x) * (-(beta * x⁻¹)) = 0 ∧
    stock x * (beta * x) ^ 2 + (1 - stock x) * (-(beta * x⁻¹)) ^ 2 = beta ^ 2 := by
  obtain ⟨h₁, h₂⟩ := centered_unit_rms_sq hx
  constructor
  · calc
      _ = beta * (stock x * x + (1 - stock x) * (-x⁻¹)) := by ring
      _ = 0 := by rw [h₁, mul_zero]
  · calc
      _ = beta ^ 2 * (stock x * x ^ 2 + (1 - stock x) * (-x⁻¹) ^ 2) := by ring
      _ = beta ^ 2 := by rw [h₂, mul_one]

theorem rareProbability_complement_ratio {p : ℝ} (hp : 0 < p) (u v : ℝ) :
    rareProbability p u v = 1 / (1 + ((1 - p) / p) * Real.exp (v - u)) := by
  rw [rareProbability, Real.exp_sub]
  let a := p * Real.exp u
  let b := (1 - p) * Real.exp v
  have ha : a ≠ 0 := ne_of_gt (by dsimp [a]; positivity)
  have h : ((1 - p) / p) * (Real.exp v / Real.exp u) = b / a := by
    simp only [a, b, div_mul_div_comm]
  rw [h]
  change a / (a + b) = 1 / (1 + b / a)
  rw [show 1 + b / a = (a + b) / a by rw [add_div, div_self ha]]
  simp [div_div_eq_mul_div]

theorem stock_complement_ratio {x : ℝ} (hx : 0 < x) :
    (1 - stock x) / stock x = x ^ 2 := by
  have hden : 0 < 1 + x ^ 2 := by positivity
  unfold stock
  field_simp
  ring

theorem tilt_eq_inverse_odds {x : ℝ} (hx : 0 < x) (beta : ℝ) :
    tilt x beta = 1 / (1 + complementOdds x beta) := by
  unfold tilt
  rw [rareProbability_complement_ratio (stock_pos x), stock_complement_ratio hx]
  unfold complementOdds
  rw [show -(beta * x⁻¹) - beta * x = -(beta * (x + x⁻¹)) by ring]

theorem tilt_deficit_le_complement_odds {x : ℝ} (hx : 0 < x) (beta : ℝ) :
    1 - tilt x beta ≤ complementOdds x beta := by
  rw [tilt_eq_inverse_odds hx]
  have hn : 0 ≤ complementOdds x beta := by unfold complementOdds; positivity
  have hd : 0 < 1 + complementOdds x beta := by positivity
  calc
    _ = complementOdds x beta / (1 + complementOdds x beta) := by field_simp; ring
    _ ≤ _ := div_le_self hn (by linarith only [hn])

theorem fixed_dose_complement_odds_upper {x beta : ℝ} (hx : 0 < x) (hb : 0 < beta) :
    complementOdds x beta ≤ 6 / (beta ^ 3 * x) := by
  have hbpos : 0 < beta * x := mul_pos hb hx
  have hp : (beta * x) ^ 3 / 6 ≤ Real.exp (beta * x) := by
    simpa using Real.pow_div_factorial_le_exp (beta * x) hbpos.le 3
  have he : Real.exp (beta * x) ≤ Real.exp (beta * (x + x⁻¹)) := by
    apply Real.exp_monotone
    exact mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (inv_nonneg.mpr hx.le)) hb.le
  have hc := hp.trans he
  unfold complementOdds
  rw [Real.exp_neg, ← div_eq_mul_inv]
  calc
    _ ≤ x ^ 2 / ((beta * x) ^ 3 / 6) :=
      div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hc
    _ = _ := by field_simp

/-- Every two-slot score pair has weighted variance equal to squared
oscillation times the product of the two stock masses. -/
theorem two_slot_variance (p u v : ℝ) :
    p * u ^ 2 + (1 - p) * v ^ 2 - (p * u + (1 - p) * v) ^ 2 =
      p * (1 - p) * (u - v) ^ 2 := by ring

/-- A strictly positive mass-product floor converts the mean-zero weighted
score budget into an oscillation bound. -/
theorem oscillation_sq_of_stock_floor {p u v floor budget : ℝ}
    (hfloor : 0 < floor) (hmass : floor ≤ p * (1 - p))
    (hcenter : p * u + (1 - p) * v = 0)
    (hbudget : p * u ^ 2 + (1 - p) * v ^ 2 ≤ budget) :
    (u - v) ^ 2 ≤ budget / floor := by
  have hs := two_slot_variance p u v
  rw [hcenter, zero_pow (by decide : (2 : ℕ) ≠ 0), sub_zero] at hs
  apply (le_div_iff₀ hfloor).2
  calc
    _ = floor * (u - v) ^ 2 := mul_comm _ _
    _ ≤ p * (1 - p) * (u - v) ^ 2 := mul_le_mul_of_nonneg_right hmass (sq_nonneg _)
    _ = p * u ^ 2 + (1 - p) * v ^ 2 := hs.symm
    _ ≤ budget := hbudget

/-- The mean-zero unit score pair and its exact finite log-odds change
for any strictly interior two-slot stock probability. -/
theorem centered_square_root_scores {p : ℝ} (hp : 0 < p) (hq : p < 1) :
    let r := Real.sqrt ((1 - p) / p)
    let h := - Real.sqrt (p / (1 - p))
    p * r + (1 - p) * h = 0 ∧
    p * r ^ 2 + (1 - p) * h ^ 2 = 1 ∧
    r - h = 1 / Real.sqrt (p * (1 - p)) := by
  intro r h
  have hq' : 0 < 1 - p := sub_pos.mpr hq
  have a : 0 < Real.sqrt p := Real.sqrt_pos.2 hp
  have b : 0 < Real.sqrt (1 - p) := Real.sqrt_pos.2 hq'
  have a2 : Real.sqrt p ^ 2 = p := Real.sq_sqrt hp.le
  have b2 : Real.sqrt (1 - p) ^ 2 = 1 - p := Real.sq_sqrt hq'.le
  have hr : r = Real.sqrt (1 - p) / Real.sqrt p := Real.sqrt_div hq'.le _
  have hh : h = -(Real.sqrt p / Real.sqrt (1 - p)) := by
    change -Real.sqrt (p / (1 - p)) = _
    rw [Real.sqrt_div hp.le]
  rw [hr, hh, Real.sqrt_mul hp.le]
  constructor
  · have he : p * (Real.sqrt (1 - p) / Real.sqrt p) = Real.sqrt p * Real.sqrt (1 - p) := by
      rw [← mul_div_assoc]
      apply (div_eq_iff a.ne').mpr
      nlinarith only [congrArg (fun d : ℝ => d * Real.sqrt (1 - p)) a2]
    have hf : (1 - p) * (Real.sqrt p / Real.sqrt (1 - p)) = Real.sqrt p * Real.sqrt (1 - p) := by
      rw [← mul_div_assoc]
      apply (div_eq_iff b.ne').mpr
      nlinarith only [congrArg (fun d : ℝ => d * Real.sqrt p) b2]
    rw [he, mul_neg, hf, add_neg_cancel]
  constructor
  · rw [neg_sq, div_pow, div_pow, a2, b2]
    field_simp
    ring
  · field_simp
    linarith only [a2, b2]

/-- At a simultaneously shrinking dose, the rare slot can still dominate.
Here its stock probability is 1/(1+x⁴), and the applied score RMS is 1/x. -/
theorem shrinking_dose_complement_odds_upper {x : ℝ} (hx : 0 < x) :
    complementOdds (x ^ 2) x⁻¹ ≤ 120 / x := by
  have hp : x ^ 5 / 120 ≤ Real.exp x := by
    simpa using Real.pow_div_factorial_le_exp x hx.le 5
  have hbase : x⁻¹ * x ^ 2 = x := by
    field_simp
  have he : Real.exp x ≤ Real.exp (x⁻¹ * (x ^ 2 + (x ^ 2)⁻¹)) := by
    apply Real.exp_monotone
    rw [mul_add, hbase]
    exact le_add_of_nonneg_right (by positivity)
  have hc := hp.trans he
  unfold complementOdds
  rw [Real.exp_neg, ← div_eq_mul_inv]
  calc
    _ ≤ (x ^ 2) ^ 2 / (x ^ 5 / 120) :=
      div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hc
    _ = _ := by field_simp

private theorem stock_le_inv {x : ℝ} (hx : 1 ≤ x) : stock x ≤ 1 / x := by
  have hp : 0 < x := lt_of_lt_of_le zero_lt_one hx
  have hsq : x ≤ x ^ 2 := by nlinarith only [mul_nonneg hp.le (sub_nonneg.mpr hx)]
  exact (stock_le_inv_square hp).trans (div_le_div_of_nonneg_left zero_le_one hp hsq)

private theorem reciprocal_lt_of_lt {x tol : ℝ} (hx : 0 < x) (htol : 0 < tol)
    (h : 1 / tol < x) : x⁻¹ < tol := by
  rw [← one_div]
  exact (div_lt_iff₀ hx).mpr (by
    have hh := (div_lt_iff₀ htol).mp h
    linarith only [hh, mul_comm x tol])

/-- For any fixed positive score dose and any tolerance, a positive stock
distribution and its tilted row differ in rare mass by more than 1−tolerance. -/
theorem fixed_dose_near_total_reallocation {beta tol : ℝ}
    (hb : 0 < beta) (htol : 0 < tol) :
    ∃ x : ℝ, 1 ≤ x ∧ 1 - tol < tilt x beta - stock x := by
  have hhalf : 0 < tol / 2 := by positivity
  have hb3 : 0 < beta ^ 3 := by positivity
  obtain ⟨x, hx⟩ := exists_gt (max 1 (max (1 / (tol / 2)) (12 / (tol * beta ^ 3))))
  have hx1 : 1 ≤ x := (le_max_left _ _).trans hx.le
  have hxp : 0 < x := lt_of_lt_of_le zero_lt_one hx1
  have hstock : stock x < tol / 2 :=
    (stock_le_inv hx1).trans_lt (by
      rw [one_div]
      exact reciprocal_lt_of_lt hxp hhalf ((le_max_left _ _).trans_lt ((le_max_right _ _).trans_lt hx)))
  have hlarge : 12 / (tol * beta ^ 3) < x :=
    (le_max_right _ _).trans_lt ((le_max_right _ _).trans_lt hx)
  have hden : 0 < beta ^ 3 * x := mul_pos hb3 hxp
  have hsmall : 6 / (beta ^ 3 * x) < tol / 2 := by
    have hh := (div_lt_iff₀ (mul_pos htol hb3)).mp hlarge
    apply (div_lt_iff₀ hden).mpr
    linarith only [hh]
  have htilt := ((tilt_deficit_le_complement_odds hxp beta).trans
    (fixed_dose_complement_odds_upper hxp hb)).trans_lt hsmall
  exact ⟨x, hx1, by linarith only [htilt, hstock]⟩

/-- There is no nontrivial uniform continuity bound in the stock-dependent
weighted score RMS. A perturbation with arbitrarily small centered RMS can
move almost all binary probability mass. -/
theorem arbitrarily_small_rms_near_total_reallocation {budget tol : ℝ}
    (hbudget : 0 < budget) (htol : 0 < tol) :
    ∃ p u v : ℝ, 0 < p ∧ p < 1 ∧ p * u + (1 - p) * v = 0 ∧
      p * u ^ 2 + (1 - p) * v ^ 2 < budget ^ 2 ∧
      1 - tol < rareProbability p u v - p := by
  have hhalf : 0 < tol / 2 := by positivity
  obtain ⟨x, hx⟩ := exists_gt (max 1 (max (1 / budget) (max (1 / (tol / 2)) (240 / tol))))
  have hx1 : 1 ≤ x := (le_max_left _ _).trans hx.le
  have hxp : 0 < x := lt_of_lt_of_le zero_lt_one hx1
  have hsq : x ≤ x ^ 2 := by nlinarith only [mul_nonneg hxp.le (sub_nonneg.mpr hx1)]
  have hsq1 : 1 ≤ x ^ 2 := hx1.trans hsq
  have hp : 0 < x ^ 2 := by positivity
  have hrms : x⁻¹ < budget :=
    reciprocal_lt_of_lt hxp hbudget ((le_max_left _ _).trans_lt ((le_max_right _ _).trans_lt hx))
  have hmass : stock (x ^ 2) < tol / 2 := calc
    _ ≤ 1 / x ^ 2 := stock_le_inv hsq1
    _ ≤ 1 / x := div_le_div_of_nonneg_left zero_le_one hxp hsq
    _ < tol / 2 := by
      rw [one_div]
      apply reciprocal_lt_of_lt hxp hhalf
      exact (le_max_left _ _).trans_lt ((le_max_right _ _).trans_lt ((le_max_right _ _).trans_lt hx))
  have hlarge : 240 / tol < x :=
    (le_max_right _ _).trans_lt ((le_max_right _ _).trans_lt ((le_max_right _ _).trans_lt hx))
  have hsmall : 120 / x < tol / 2 := by
    have hh := (div_lt_iff₀ htol).mp hlarge
    apply (div_lt_iff₀ hxp).mpr
    linarith only [hh]
  have htilt := ((tilt_deficit_le_complement_odds hp x⁻¹).trans
    (shrinking_dose_complement_odds_upper hxp)).trans_lt hsmall
  obtain ⟨hmean, hvariance⟩ := centered_scaled_rms_sq hp x⁻¹
  refine ⟨stock (x ^ 2), x⁻¹ * x ^ 2, -(x⁻¹ * (x ^ 2)⁻¹),
    stock_pos _, stock_lt_one hp, hmean, ?_, ?_⟩
  · rw [hvariance]
    exact pow_lt_pow_left₀ hrms (by positivity) (by decide)
  · change 1 - tol < tilt (x ^ 2) x⁻¹ - stock (x ^ 2)
    linarith only [htilt, hmass]

/-- The log odds shift equals the score difference exactly. -/
theorem rareProbability_log_odds {p : ℝ} (hp : 0 < p) (hq : p < 1)
    (u v : ℝ) :
    Real.log (rareProbability p u v / (1 - rareProbability p u v)) =
      Real.log (p / (1 - p)) + (u - v) := by
  let a := p * Real.exp u
  let b := (1 - p) * Real.exp v
  have hq' : 0 < 1 - p := sub_pos.mpr hq
  have ha : 0 < a := by dsimp [a]; positivity
  have hb : 0 < b := by dsimp [b]; positivity
  have hab : 0 < a + b := add_pos ha hb
  have hcomp : 1 - a / (a + b) = b / (a + b) := by
    field_simp
    ring
  change Real.log ((a / (a + b)) / (1 - a / (a + b))) = _
  rw [hcomp]
  have hr : (a / (a + b)) / (b / (a + b)) = a / b := by field_simp
  rw [hr, show a / b = (p / (1 - p)) * Real.exp (u - v) by
    rw [Real.exp_sub]; simp only [a, b, div_mul_div_comm]]
  rw [Real.log_mul (ne_of_gt (div_pos hp hq')) (ne_of_gt (Real.exp_pos _)), Real.log_exp]

theorem unit_scores_tilt_log_odds {p : ℝ} (hp : 0 < p) (hq : p < 1) (beta : ℝ) :
    let r := Real.sqrt ((1 - p) / p)
    let h := -Real.sqrt (p / (1 - p))
    let q := rareProbability p (beta * r) (beta * h)
    Real.log (q / (1 - q)) =
      Real.log (p / (1 - p)) + beta / Real.sqrt (p * (1 - p)) := by
  intro r h q
  rw [show q = rareProbability p (beta * r) (beta * h) by rfl,
    rareProbability_log_odds hp hq,
    show beta * r - beta * h = beta * (r - h) by ring]
  have hs : r - h = 1 / Real.sqrt (p * (1 - p)) := (centered_square_root_scores hp hq).2.2
  rw [hs, mul_one_div]

theorem nonpositive_dose_rare_le_stock {x beta : ℝ} (hx : 0 < x) (hb : beta ≤ 0) :
    tilt x beta ≤ stock x := by
  have hv : 0 ≤ -(beta * (x + x⁻¹)) := by
    exact neg_nonneg.mpr (mul_nonpos_of_nonpos_of_nonneg hb (by positivity))
  have hm : x ^ 2 ≤ complementOdds x beta := by
    unfold complementOdds
    simpa only [mul_one] using
      mul_le_mul_of_nonneg_left (Real.one_le_exp_iff.mpr hv) (sq_nonneg x)
  rw [tilt_eq_inverse_odds hx, stock]
  exact div_le_div_of_nonneg_left zero_le_one (by positivity) (add_le_add_left hm _)

/-- Both symmetric and antisymmetric finite responses approach one half
along the vanishing-RMS construction, even though the stock mass vanishes. -/
theorem shrinking_dose_odd_even_ranges {x : ℝ} (hx : 1 ≤ x) :
    let p := stock (x ^ 2)
    let plus := tilt (x ^ 2) x⁻¹
    let minus := tilt (x ^ 2) (-x⁻¹)
    (1 / 2 - 121 / (2 * x) ≤ (plus - minus) / 2 ∧ (plus - minus) / 2 ≤ 1 / 2) ∧
    (1 / 2 - 61 / x ≤ (plus + minus) / 2 - p ∧ (plus + minus) / 2 - p ≤ 1 / 2) := by
  intro p plus minus
  have hxp : 0 < x := lt_of_lt_of_le zero_lt_one hx
  have hsq : x ≤ x ^ 2 := by nlinarith only [mul_nonneg hxp.le (sub_nonneg.mpr hx)]
  have hp : 0 < x ^ 2 := by positivity
  have hmass : p ≤ 1 / x := calc
    _ ≤ 1 / x ^ 2 := stock_le_inv (hx.trans hsq)
    _ ≤ 1 / x := div_le_div_of_nonneg_left zero_le_one hxp hsq
  have hplus : 1 - plus ≤ 120 / x := (tilt_deficit_le_complement_odds hp x⁻¹).trans
    (shrinking_dose_complement_odds_upper hxp)
  have hminus : minus ≤ p := nonpositive_dose_rare_le_stock hp (neg_nonpos.mpr (inv_nonneg.mpr hxp.le))
  have hminus0 : 0 ≤ minus := by
    dsimp only [minus]
    rw [tilt_eq_inverse_odds hp]
    unfold complementOdds
    positivity
  have hplus1 : plus ≤ 1 := by
    dsimp only [plus]
    rw [tilt_eq_inverse_odds hp]
    apply (div_le_iff₀ (by unfold complementOdds; positivity)).mpr
    have hnonneg : 0 ≤ complementOdds (x ^ 2) x⁻¹ := by unfold complementOdds; positivity
    linarith only [hnonneg]
  have hp0 : 0 ≤ p := (stock_pos _).le
  have hmul : 121 / (2 * x) = (121 / x) / 2 := by field_simp
  rw [hmul]
  simp only [div_eq_mul_inv, one_mul] at hmass hplus ⊢
  exact ⟨⟨by linarith only [hmass, hplus, hminus],
      by linarith only [hplus1, hminus0]⟩,
    ⟨by linarith only [hplus, hmass, hminus0],
      by linarith only [hplus1, hminus, hp0]⟩⟩

end KAM.RareTail
