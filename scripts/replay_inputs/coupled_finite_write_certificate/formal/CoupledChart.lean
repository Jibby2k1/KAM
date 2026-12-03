import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-! Finite signed exponential bounds for a single shared query. -/

namespace KAM.CoupledChart

open scoped BigOperators InnerProductSpace

/-- An affine majorant at the symmetric endpoints majorizes the exponential on
the whole intervening interval, including a zero-width interval. -/
theorem exp_affine_upper_of_endpoints {z limit intercept slope : ℝ}
    (hz : |z| ≤ limit) (hl : Real.exp (-limit) ≤ intercept - slope * limit)
    (hr : Real.exp limit ≤ intercept + slope * limit) :
    Real.exp z ≤ intercept + slope * z := by
  by_cases hzero : limit = 0
  · have hz0 : z = 0 := abs_eq_zero.mp (le_antisymm (hzero ▸ hz) (abs_nonneg _))
    simpa [hzero, hz0] using hr
  have hpos : 0 < limit := lt_of_le_of_ne ((abs_nonneg z).trans hz) (Ne.symm hzero)
  let x := (limit - z) / (2 * limit)
  let y := (limit + z) / (2 * limit)
  have hx : 0 ≤ x := div_nonneg (sub_nonneg.mpr (abs_le.mp hz).2) (by positivity)
  have hy : 0 ≤ y := div_nonneg (by linarith only [(abs_le.mp hz).1]) (by positivity)
  have hsum : x + y = 1 := by
    dsimp [x, y]
    field_simp
    ring
  have hpoint : x * (-limit) + y * limit = z := by
    dsimp [x, y]
    field_simp
    ring
  have hcv := convexOn_exp.2 (Set.mem_univ (-limit)) (Set.mem_univ limit) hx hy hsum
  simp only [smul_eq_mul, hpoint] at hcv
  calc
    Real.exp z ≤ x * Real.exp (-limit) + y * Real.exp limit := hcv
    _ ≤ x * (intercept - slope * limit) + y * (intercept + slope * limit) :=
      add_le_add (mul_le_mul_of_nonneg_left hl hx) (mul_le_mul_of_nonneg_left hr hy)
    _ = (x + y) * intercept + slope * (x * (-limit) + y * limit) := by ring
    _ = intercept + slope * z := by rw [hsum, hpoint, one_mul]

/-- Exact or outward endpoint values give an interpolating affine bound. -/
theorem exp_upper_secant {z limit lowerNode upperNode : ℝ} (hpos : 0 < limit)
    (hz : |z| ≤ limit) (hl : Real.exp (-limit) ≤ lowerNode)
    (hr : Real.exp limit ≤ upperNode) :
    Real.exp z ≤ (upperNode + lowerNode) / 2 + ((upperNode - lowerNode) / (2 * limit)) * z := by
  apply exp_affine_upper_of_endpoints hz
  · convert hl using 1
    field_simp
    ring
  · convert hr using 1
    field_simp
    ring

/-- Rounding the slope can be compensated by an outward intercept adjustment. -/
theorem affine_majorant_rounding {z limit intercept slope roundedIntercept roundedSlope : ℝ}
    (hz : |z| ≤ limit)
    (hround : intercept + |roundedSlope - slope| * limit ≤ roundedIntercept) :
    intercept + slope * z ≤ roundedIntercept + roundedSlope * z := by
  have h :
      (slope - roundedSlope) * z ≤ |roundedSlope - slope| * limit := calc
    (slope - roundedSlope) * z ≤ |(slope - roundedSlope) * z| := le_abs_self _
    _ = |roundedSlope - slope| * |z| := by rw [abs_mul, abs_sub_comm slope roundedSlope]
    _ ≤ |roundedSlope - slope| * limit := mul_le_mul_of_nonneg_left hz (abs_nonneg _)
  linarith only [hround, h]

theorem two_mul_le_exp_sub_exp_neg {limit : ℝ} (hlimit : 0 ≤ limit) :
    2 * limit ≤ Real.exp limit - Real.exp (-limit) := by
  let f (x : ℝ) := Real.exp x - Real.exp (-x) - 2 * x
  have hd (x : ℝ) :
      HasDerivAt f (Real.exp x + Real.exp (-x) - 2) x := by
    have hp := Real.hasDerivAt_exp x
    have hm := ((hasDerivAt_id x).neg).exp
    have hl := (hasDerivAt_id x).const_mul (2 : ℝ)
    simpa only [Pi.neg_apply, id_eq, mul_one, mul_neg, sub_neg_eq_add] using (hp.sub hm).sub hl
  have hnonneg (x : ℝ) : 0 ≤ deriv f x := by
    rw [(hd x).deriv]
    linarith only [Real.add_one_le_exp x, Real.add_one_le_exp (-x)]
  have hmono : Monotone f :=
    monotone_of_deriv_nonneg (fun x => (hd x).differentiableAt) hnonneg
  have h := hmono hlimit
  have hf0 : f 0 = 0 := by simp [f]
  rw [hf0] at h
  exact sub_nonneg.mp h

/-- The largest first-order exponential remainder on a symmetric interval is
at its positive endpoint. -/
theorem exp_taylor_upper_symmetric {z limit : ℝ} (hz : |z| ≤ limit) :
    Real.exp z ≤ 1 + z + (Real.exp limit - 1 - limit) := by
  have hh := two_mul_le_exp_sub_exp_neg ((abs_nonneg z).trans hz)
  calc
    Real.exp z ≤ (Real.exp limit - limit) + 1 * z := by
      apply exp_affine_upper_of_endpoints hz <;> linarith only [hh]
    _ = 1 + z + (Real.exp limit - 1 - limit) := by ring

variable {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A coefficient-weighted center gives zero weighted displacement. -/
theorem center_cancels (slots : Finset ι) (w : ι → ℝ) (q : ι → E)
    (hm : 0 < ∑ i ∈ slots, w i) :
    ∑ i ∈ slots, w i • (q i - (∑ j ∈ slots, w j)⁻¹ • ∑ j ∈ slots, w j • q j) = 0 := by
  simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, smul_smul, ← Finset.sum_mul,
    mul_inv_cancel₀ (ne_of_gt hm), one_smul, sub_self]

/-- Collapsing all inner products first preserves their common query. -/
theorem weighted_inner_sum (slots : Finset ι) (w : ι → ℝ) (q : ι → E) (a : E) :
    ∑ i ∈ slots, w i * ⟪q i, a⟫_ℝ = ⟪∑ i ∈ slots, w i • q i, a⟫_ℝ := by
  simp only [sum_inner, real_inner_smul_left]

/-- The centered negative terms form a lower bound equal to their total mass.
The supporting tangent of the convex exponential proves this instance of
weighted Jensen directly. -/
theorem centered_weighted_exp_lower (slots : Finset ι) (w : ι → ℝ) (q : ι → E) (a : E)
    (hw : ∀ i ∈ slots, 0 ≤ w i) (hc : ∑ i ∈ slots, w i • q i = 0) :
    ∑ i ∈ slots, w i ≤ ∑ i ∈ slots, w i * Real.exp ⟪q i, a⟫_ℝ := by
  have hsum : ∑ i ∈ slots, w i * ⟪q i, a⟫_ℝ = 0 := by
    rw [weighted_inner_sum, hc]
    simp
  have hpoint (i : ι) (hi : i ∈ slots) :
      w i * (⟪q i, a⟫_ℝ + 1) ≤ w i * Real.exp ⟪q i, a⟫_ℝ :=
    mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (hw i hi)
  have h := Finset.sum_le_sum hpoint
  simpa only [mul_add, mul_one, Finset.sum_add_distrib, hsum, zero_add] using h

private theorem inner_ball_upper (g a : E) {r : ℝ} (ha : ‖a‖ ≤ r) :
    ⟪g, a⟫_ℝ ≤ r * ‖g‖ := calc
  ⟪g, a⟫_ℝ ≤ |⟪g, a⟫_ℝ| := le_abs_self _
  _ ≤ ‖g‖ * ‖a‖ := abs_real_inner_le_norm _ _
  _ ≤ ‖g‖ * r := mul_le_mul_of_nonneg_left ha (norm_nonneg _)
  _ = r * ‖g‖ := mul_comm _ _

/-- Bound a sum of signed exponentials by applying affine majorants only to
positive terms and evaluating one support function for the shared query. -/
theorem coupled_secant_bound (slots : Finset ι) (pos neg intercept slope : ι → ℝ)
    (q : ι → E) (a : E) {r : ℝ}
    (hp : ∀ i ∈ slots, 0 ≤ pos i) (hn : ∀ i ∈ slots, 0 ≤ neg i)
    (centered : ∑ i ∈ slots, neg i • q i = 0)
    (hrow : ∀ i ∈ slots, 0 < pos i →
      Real.exp ⟪q i, a⟫_ℝ ≤ intercept i + slope i * ⟪q i, a⟫_ℝ)
    (ha : ‖a‖ ≤ r) :
    ∑ i ∈ slots, (pos i - neg i) * Real.exp ⟪q i, a⟫_ℝ ≤
      (∑ i ∈ slots, pos i * intercept i) - (∑ i ∈ slots, neg i) +
        r * ‖∑ i ∈ slots, (pos i * slope i) • q i‖ := by
  have hp' (i : ι) (hi : i ∈ slots) :
      pos i * Real.exp ⟪q i, a⟫_ℝ ≤
        pos i * intercept i + (pos i * slope i) * ⟪q i, a⟫_ℝ := by
    by_cases hz : pos i = 0
    · simp [hz]
    have h := hrow i hi (lt_of_le_of_ne (hp i hi) (Ne.symm hz))
    simpa only [mul_add, mul_assoc] using mul_le_mul_of_nonneg_left h (hp i hi)
  have hpos := Finset.sum_le_sum hp'
  rw [Finset.sum_add_distrib, weighted_inner_sum] at hpos
  have hneg := centered_weighted_exp_lower slots neg q a hn centered
  have hb := inner_ball_upper (∑ i ∈ slots, (pos i * slope i) • q i) a ha
  simp only [sub_mul, Finset.sum_sub_distrib]
  linarith only [hpos, hneg, hb]

/-- The shared-query Taylor majorant retains cancellation among both signs in
the exact linear term and adds only positive-term remainders. -/
theorem coupled_taylor_bound (slots : Finset ι) (pos neg limit : ι → ℝ)
    (q : ι → E) (a : E) {r : ℝ}
    (hp : ∀ i ∈ slots, 0 ≤ pos i) (hn : ∀ i ∈ slots, 0 ≤ neg i)
    (hrow : ∀ i ∈ slots, 0 < pos i → |⟪q i, a⟫_ℝ| ≤ limit i)
    (ha : ‖a‖ ≤ r) :
    ∑ i ∈ slots, (pos i - neg i) * Real.exp ⟪q i, a⟫_ℝ ≤
      (∑ i ∈ slots, (pos i - neg i)) +
        (∑ i ∈ slots, pos i * (Real.exp (limit i) - 1 - limit i)) +
        r * ‖∑ i ∈ slots, (pos i - neg i) • q i‖ := by
  have hpoint (i : ι) (hi : i ∈ slots) :
      (pos i - neg i) * Real.exp ⟪q i, a⟫_ℝ ≤
        (pos i - neg i) + pos i * (Real.exp (limit i) - 1 - limit i) +
          (pos i - neg i) * ⟪q i, a⟫_ℝ := by
    have hn' := mul_le_mul_of_nonneg_left (Real.add_one_le_exp ⟪q i, a⟫_ℝ) (hn i hi)
    have hp' : pos i * Real.exp ⟪q i, a⟫_ℝ ≤
        pos i * (1 + ⟪q i, a⟫_ℝ + (Real.exp (limit i) - 1 - limit i)) := by
      by_cases hz : pos i = 0
      · simp [hz]
      exact mul_le_mul_of_nonneg_left
        (exp_taylor_upper_symmetric (hrow i hi (lt_of_le_of_ne (hp i hi) (Ne.symm hz)))) (hp i hi)
    linarith only [hp', hn']
  have h := Finset.sum_le_sum hpoint
  simp only [Finset.sum_add_distrib] at h
  rw [weighted_inner_sum] at h
  exact h.trans (add_le_add_left (inner_ball_upper _ _ ha) _)

/-- An outward row width times an outward query radius covers the row score. -/
theorem row_score_within_radius {q a : E} {r width : ℝ} (hq : ‖q‖ ≤ width)
    (ha : ‖a‖ ≤ r) : |⟪q, a⟫_ℝ| ≤ r * width := calc
  |⟪q, a⟫_ℝ| ≤ ‖q‖ * ‖a‖ := abs_real_inner_le_norm _ _
  _ ≤ width * r := mul_le_mul hq ha (norm_nonneg _) ((norm_nonneg _).trans hq)
  _ = r * width := mul_comm _ _

/-- Shifting every score by the same scalar changes the signed numerator only
by a positive factor. -/
theorem shift_signed_numerator (slots : Finset ι) (coefficient score : ι → ℝ) (center : ℝ) :
    ∑ i ∈ slots, coefficient i * Real.exp (score i - center) =
      (∑ i ∈ slots, coefficient i * Real.exp (score i)) / Real.exp center := by
  simp only [Real.exp_sub, ← mul_div_assoc, ← Finset.sum_div]

/-- Signed positive and negative masses exactly recover signed coefficients. -/
theorem split_signed_mass (c : ℝ) : max c 0 - max (-c) 0 = c := by
  by_cases hc : 0 ≤ c
  · rw [max_eq_left hc, max_eq_right (neg_nonpos.mpr hc), sub_zero]
  · have hc' := le_of_not_ge hc
    rw [max_eq_right hc', max_eq_left (neg_nonneg.mpr hc')]
    ring

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- A write within the declared tolerance must have a large enough component
along any witness, including a witness proposed by an approximate solve. -/
theorem target_witness_lower (target write witness : F) {tol errorBudget : ℝ}
    (htol : ‖target - write‖ ≤ tol * ‖target‖)
    (hbudget : tol * ‖target‖ * ‖witness‖ ≤ errorBudget) :
    ⟪witness, target⟫_ℝ - errorBudget ≤ ⟪witness, write⟫_ℝ := by
  have h := (inner_ball_upper witness (target - write) htol).trans hbudget
  rw [inner_sub_right] at h
  linarith only [h]

/-- Normalized read displacement with a fixed outside attention mass. -/
noncomputable def writeDisplacement (slots : Finset ι) (p score : ι → ℝ)
    (value : ι → F) (mass : ℝ) : F :=
  mass • ((∑ i ∈ slots, p i * Real.exp (score i))⁻¹ •
    (∑ i ∈ slots, (p i * Real.exp (score i)) • value i) -
    (∑ i ∈ slots, p i • value i))

/-- The reference payoff plus the target witness threshold gives the signed
coefficients.  A matching write necessarily has a nonnegative numerator. -/
theorem write_match_implies_nonnegative_numerator
    (slots : Finset ι) (p score : ι → ℝ) (value : ι → F) (target witness : F)
    {mass tol errorBudget : ℝ} (hmass : 0 < mass)
    (hz : 0 < ∑ i ∈ slots, p i * Real.exp (score i))
    (htol : ‖target - writeDisplacement slots p score value mass‖ ≤ tol * ‖target‖)
    (hbudget : tol * ‖target‖ * ‖witness‖ ≤ errorBudget) :
    0 ≤ ∑ i ∈ slots,
      (p i * (⟪witness, value i⟫_ℝ -
        ((∑ j ∈ slots, p j * ⟪witness, value j⟫_ℝ) +
          (⟪witness, target⟫_ℝ - errorBudget) / mass))) * Real.exp (score i) := by
  let stock := ∑ j ∈ slots, p j * ⟪witness, value j⟫_ℝ
  let payoff := ∑ i ∈ slots, (p i * Real.exp (score i)) * ⟪witness, value i⟫_ℝ
  let normalizer := ∑ i ∈ slots, p i * Real.exp (score i)
  let theta := stock + (⟪witness, target⟫_ℝ - errorBudget) / mass
  have hs := target_witness_lower target _ witness htol hbudget
  simp only [writeDisplacement, real_inner_smul_right, inner_sub_right, inner_sum] at hs
  change ⟪witness, target⟫_ℝ - errorBudget ≤ mass * (normalizer⁻¹ * payoff - stock) at hs
  have hdiff : (⟪witness, target⟫_ℝ - errorBudget) / mass ≤ normalizer⁻¹ * payoff - stock := by
    apply (div_le_iff₀ hmass).mpr
    simpa only [mul_comm] using hs
  have htheta : theta * normalizer ≤ payoff := by
    apply (le_div_iff₀ hz).mp
    change theta ≤ payoff / normalizer
    rw [div_eq_mul_inv, mul_comm payoff]
    dsimp only [theta]
    linarith only [hdiff]
  have writer (i : ι) :
      (p i * (⟪witness, value i⟫_ℝ - theta)) * Real.exp (score i) =
        (p i * Real.exp (score i)) * ⟪witness, value i⟫_ℝ -
          theta * (p i * Real.exp (score i)) := by ring
  change 0 ≤ ∑ i ∈ slots, (p i * (⟪witness, value i⟫_ℝ - theta)) * Real.exp (score i)
  simp only [writer, Finset.sum_sub_distrib, ← Finset.mul_sum]
  exact sub_nonneg.mpr htheta

/-- Strict negativity of a shifted numerator contradicts a write match. -/
theorem negative_shifted_numerator_excludes_write
    (slots : Finset ι) (p score : ι → ℝ) (value : ι → F) (target witness : F)
    {mass tol errorBudget center : ℝ} (hmass : 0 < mass)
    (hz : 0 < ∑ i ∈ slots, p i * Real.exp (score i))
    (hbudget : tol * ‖target‖ * ‖witness‖ ≤ errorBudget)
    (negative : (∑ i ∈ slots,
      (p i * (⟪witness, value i⟫_ℝ -
        ((∑ j ∈ slots, p j * ⟪witness, value j⟫_ℝ) +
          (⟪witness, target⟫_ℝ - errorBudget) / mass))) *
        Real.exp (score i - center)) < 0) :
    tol * ‖target‖ < ‖target - writeDisplacement slots p score value mass‖ := by
  by_contra! h
  have hn := write_match_implies_nonnegative_numerator slots p score value target witness
    hmass hz h hbudget
  rw [shift_signed_numerator] at negative
  exact not_lt_of_ge (div_nonneg hn (Real.exp_pos center).le) negative

/-- Signed weights for a witness comparison at the declared write tolerance. -/
noncomputable def witnessCoefficients (slots : Finset ι) (p : ι → ℝ)
    (value : ι → F) (target witness : F) (mass errorBudget : ℝ) (i : ι) : ℝ :=
  p i * (⟪witness, value i⟫_ℝ -
    ((∑ j ∈ slots, p j * ⟪witness, value j⟫_ℝ) +
      (⟪witness, target⟫_ℝ - errorBudget) / mass))

/-- Uniform finite exclusion on a whole query ball, using a rounded affine
majorant on each positive row and a common center for the negative rows. -/
theorem finite_coupled_secant_certificate
    (slots : Finset ι) (p width intercept slope : ι → ℝ) (key : ι → E)
    (value : ι → F) (target witness : F) {mass tol errorBudget r : ℝ}
    (hs : slots.Nonempty) (hp : ∀ i ∈ slots, 0 < p i) (hmass : 0 < mass)
    (hbudget : tol * ‖target‖ * ‖witness‖ ≤ errorBudget) :
    let c := witnessCoefficients slots p value target witness mass errorBudget
    let pos := fun i => max (c i) 0
    let neg := fun i => max (-c i) 0
    let center := (∑ i ∈ slots, neg i)⁻¹ • ∑ i ∈ slots, neg i • key i
    let q := fun i => key i - center
    (0 < ∑ i ∈ slots, neg i) →
    (∀ i ∈ slots, 0 < pos i →
      ‖q i‖ ≤ width i ∧
      Real.exp (-(r * width i)) ≤ intercept i - slope i * (r * width i) ∧
      Real.exp (r * width i) ≤ intercept i + slope i * (r * width i)) →
    ((∑ i ∈ slots, pos i * intercept i) - (∑ i ∈ slots, neg i) +
      r * ‖∑ i ∈ slots, (pos i * slope i) • q i‖ < 0) →
    ∀ a : E, ‖a‖ ≤ r →
      tol * ‖target‖ <
        ‖target - writeDisplacement slots p (fun i => ⟪key i, a⟫_ℝ) value mass‖ := by
  intro c pos neg center q hn hrow hneg a ha
  have hc : ∑ i ∈ slots, neg i • q i = 0 := center_cancels slots neg key hn
  have hsec := coupled_secant_bound slots pos neg intercept slope q a
    (fun i _ => le_max_right (c i) 0) (fun i _ => le_max_right (-c i) 0)
    hc (fun i hi hpos => exp_affine_upper_of_endpoints
      (row_score_within_radius (hrow i hi hpos).1 ha)
      (hrow i hi hpos).2.1 (hrow i hi hpos).2.2) ha
  have hstrict := hsec.trans_lt hneg
  have hz : 0 < ∑ i ∈ slots, p i * Real.exp ⟪key i, a⟫_ℝ :=
    Finset.sum_pos (fun i hi => mul_pos (hp i hi) (Real.exp_pos _)) hs
  apply negative_shifted_numerator_excludes_write slots p (fun i => ⟪key i, a⟫_ℝ)
    value target witness hmass hz hbudget (center := ⟪center, a⟫_ℝ)
  simpa only [q, inner_sub_left, pos, neg, split_signed_mass, c, witnessCoefficients] using hstrict

/-- Uniform finite exclusion on a whole query ball from the signed shared
Taylor bound. Remainder enclosures may be chosen outside Lean and supplied as
inequalities. -/
theorem finite_coupled_taylor_certificate
    (slots : Finset ι) (p width upper : ι → ℝ) (key : ι → E) (center : E)
    (value : ι → F) (target witness : F) {mass tol errorBudget r : ℝ}
    (hs : slots.Nonempty) (hp : ∀ i ∈ slots, 0 < p i) (hmass : 0 < mass)
    (hbudget : tol * ‖target‖ * ‖witness‖ ≤ errorBudget) :
    let c := witnessCoefficients slots p value target witness mass errorBudget
    let pos := fun i => max (c i) 0
    let q := fun i => key i - center
    (∀ i ∈ slots, ‖q i‖ ≤ width i) →
    (∀ i ∈ slots, Real.exp (r * width i) - 1 - r * width i ≤ upper i) →
    ((∑ i ∈ slots, c i) + (∑ i ∈ slots, pos i * upper i) +
      r * ‖∑ i ∈ slots, c i • q i‖ < 0) →
    ∀ a : E, ‖a‖ ≤ r →
      tol * ‖target‖ <
        ‖target - writeDisplacement slots p (fun i => ⟪key i, a⟫_ℝ) value mass‖ := by
  intro c pos q hw hu hneg a ha
  let neg := fun i => max (-c i) 0
  have htay := coupled_taylor_bound slots pos neg (fun i => r * width i) q a
    (fun i _ => le_max_right (c i) 0) (fun i _ => le_max_right (-c i) 0)
    (fun i hi _ => row_score_within_radius (hw i hi) ha) ha
  have hc (i : ι) : pos i - neg i = c i := split_signed_mass _
  simp only [hc] at htay
  have hbound :
      (∑ i ∈ slots, pos i * (Real.exp (r * width i) - 1 - r * width i)) ≤
        ∑ i ∈ slots, pos i * upper i :=
    Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left (hu i hi) (le_max_right (c i) 0))
  have hn : (∑ i ∈ slots, c i * Real.exp ⟪q i, a⟫_ℝ) < 0 := by
    linarith only [htay, hbound, hneg]
  have hz : 0 < ∑ i ∈ slots, p i * Real.exp ⟪key i, a⟫_ℝ :=
    Finset.sum_pos (fun i hi => mul_pos (hp i hi) (Real.exp_pos _)) hs
  apply negative_shifted_numerator_excludes_write slots p (fun i => ⟪key i, a⟫_ℝ)
    value target witness hmass hz hbudget (center := ⟪center, a⟫_ℝ)
  simpa only [q, inner_sub_left, c, witnessCoefficients] using hn

/-- Exact separating fixture with rows `(-1,-1,1,1)` and signed coefficients
`(1,-11/10,1,-11/10)`. The coupled secant upper equals -3/20. The independent
boxes referenced to zero or to either distinct row both have positive uppers. -/
theorem independent_box_misses_shared_cancellation :
    let r : ℝ := Real.log (5 / 4)
    Real.exp r + Real.exp (-r) - 11 / 5 = -3 / 20 ∧
    2 * Real.exp r - (11 / 5) * Real.exp (-r) = 37 / 50 ∧
    1 + Real.exp (2 * r) - (11 / 10) * (1 + Real.exp (-(2 * r))) = 1517 / 2000 := by
  intro r
  have h1 : Real.exp r = 5 / 4 := by
    dsimp [r]
    exact Real.exp_log (by norm_num)
  have h2 : Real.exp (2 * r) = (5 / 4) ^ 2 := by
    rw [two_mul, Real.exp_add, h1, pow_two]
  rw [Real.exp_neg r, Real.exp_neg (2 * r), h1, h2]
  norm_num

end KAM.CoupledChart
