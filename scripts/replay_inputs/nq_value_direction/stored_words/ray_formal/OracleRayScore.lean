import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Exact per-token decomposition for stock-anchored held rays and a binary normalization example. -/

namespace KAM.OracleRayScore

noncomputable def odd (plus minus : ℝ) : ℝ := (plus - minus) / 2

/-- Subtracting the score tangent splits exactly into the gold-logit and normalizer residuals. -/
theorem score_odd_remainder (goldPlus goldMinus normPlus normMinus goldTangent normTangent t : ℝ) :
    odd (goldPlus - normPlus) (goldMinus - normMinus) - t * (goldTangent - normTangent) =
      (odd goldPlus goldMinus - t * goldTangent) -
        (odd normPlus normMinus - t * normTangent) := by
  unfold odd
  ring

/-- Differentiating the actual two signed score paths gives the corresponding difference of logit and normalizer tangents. -/
theorem score_odd_derivative (goldPlus goldMinus normPlus normMinus : ℝ → ℝ)
    (gPlus gMinus nPlus nMinus t : ℝ)
    (gp : HasDerivAt goldPlus gPlus t) (gm : HasDerivAt goldMinus gMinus t)
    (np : HasDerivAt normPlus nPlus t) (nm : HasDerivAt normMinus nMinus t) :
    HasDerivAt (fun x => odd (goldPlus x - normPlus x) (goldMinus x - normMinus x))
      ((gPlus - gMinus)/2 - (nPlus - nMinus)/2) t := by
  convert ((gp.sub np).sub (gm.sub nm)).div_const 2 using 1
  ring

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- Interpolation from a stock state begins at the stock and ends at the exact issued endpoint. -/
theorem stock_anchored_endpoints (stock endpoint : E) :
    stock + (0 : ℝ) • (endpoint - stock) = stock ∧ stock + (1 : ℝ) • (endpoint - stock) = endpoint := by
  simp only [zero_smul, add_zero, one_smul]
  constructor
  · trivial
  · abel

noncomputable def localCubic (constant linear quadratic cubic z : ℝ) : ℝ :=
  constant + linear * z + quadratic * z^2 + cubic * z^3

/-- When the represented pair shifts its center, a quadratic term survives the odd contrast. -/
theorem cubic_midpoint_remainder (c a b k midpoint halfChord t : ℝ) :
    odd (localCubic c a b k (t * (midpoint + halfChord)))
      (localCubic c a b k (t * (midpoint - halfChord))) - t * a * halfChord =
      2 * b * t^2 * midpoint * halfChord + k * t^3 * (3 * midpoint^2 * halfChord + halfChord^3) := by
  unfold odd localCubic
  ring

/-- For an exactly symmetric pair the quadratic term cancels from the odd remainder. -/
theorem symmetric_cubic_remainder (c a b k halfChord t : ℝ) :
    odd (localCubic c a b k (t * halfChord)) (localCubic c a b k (-t * halfChord)) -
      t * a * halfChord = k * t^3 * halfChord^3 := by
  unfold odd localCubic
  ring

noncomputable def binaryScore (margin : ℝ) : ℝ := -Real.log (1 + Real.exp (-margin))
noncomputable def binarySlope (margin : ℝ) : ℝ := 1 / (1 + Real.exp margin)
noncomputable def binaryOdd (margin t : ℝ) : ℝ := odd (binaryScore (margin + t)) (binaryScore (margin - t))

/-- An affine binary logit margin still has a nonlinear gold log probability. -/
theorem binary_score_derivative (margin : ℝ) : HasDerivAt binaryScore (binarySlope margin) margin := by
  have he : HasDerivAt (fun x : ℝ => Real.exp (-x)) (-Real.exp (-margin)) margin := by
    simpa only [Function.comp_def, mul_neg, mul_one] using
      (Real.hasDerivAt_exp (-margin)).comp margin (hasDerivAt_id margin).neg
  have hd := he.const_add (1 : ℝ)
  have h := (Real.hasDerivAt_log (x := 1 + Real.exp (-margin)) (by positivity)).comp margin hd
  convert h.neg using 1
  · simp only [binarySlope, Real.exp_neg, mul_neg, neg_neg]
    field_simp [Real.exp_ne_zero margin, (by positivity : 1 + Real.exp margin ≠ 0),
      (by positivity : 1 + (Real.exp margin)⁻¹ ≠ 0)]
    ring

/-- The derivative of a centered score difference averages the two one-sided score slopes. -/
theorem binary_odd_derivative (margin t : ℝ) : HasDerivAt (binaryOdd margin)
    ((binarySlope (margin + t) + binarySlope (margin - t)) / 2) t := by
  have hp := (binary_score_derivative (margin + t)).comp t ((hasDerivAt_id t).const_add margin)
  have hm := (binary_score_derivative (margin - t)).comp t ((hasDerivAt_id t).const_sub margin)
  simpa [binaryOdd, odd, Function.comp_def] using (hp.sub hm).div_const 2

/-- A positive step keeps its positive sign even when normalization compresses its odd magnitude. -/
theorem binary_odd_positive (margin size : ℝ) (step : 0 < size) : 0 < binaryOdd margin size := by
  have monotonic : StrictMono binaryScore := strictMono_of_deriv_pos (fun x => by
    rw [(binary_score_derivative x).deriv]
    unfold binarySlope
    positivity)
  have ordered : margin - size < margin + size := by linarith only [step]
  exact div_pos (sub_pos.mpr (monotonic ordered)) (by norm_num)

/-- This rational identity exposes the exact sign of the paired slope difference. -/
theorem paired_binary_slope_gap (q u : ℝ) (qpos : 0 < q) (upos : 0 < u) :
    (1/(1+q*u) + 1/(1+q/u))/2 - 1/(1+q) =
      q * (q-1) * (u-1)^2 / (2*(1+q)*(1+q*u)*(u+q)) := by
  have d1 : 1 + q*u ≠ 0 := by positivity
  have d2 : 1 + q/u ≠ 0 := by positivity
  have d3 : 1 + q ≠ 0 := by positivity
  have d4 : u + q ≠ 0 := by positivity
  field_simp [d1, d2, d3, d4, upos.ne']
  ring

/-- Below zero stock margin, the derivative of the odd finite response is strictly smaller than its stock slope. -/
theorem binary_odd_slope_compresses (margin t : ℝ) (negative : margin < 0) (positive : 0 < t) :
    (binarySlope (margin + t) + binarySlope (margin - t)) / 2 < binarySlope margin := by
  let q := Real.exp margin
  let u := Real.exp t
  have qp : 0 < q := Real.exp_pos _
  have up : 0 < u := Real.exp_pos _
  have q1 : q < 1 := by simpa [q] using (Real.exp_strictMono negative)
  have u1 : 1 < u := by simpa [u] using (Real.exp_strictMono positive)
  have signedNumerator : q * (q - 1) * (u - 1)^2 < 0 :=
    mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg qp (sub_neg.mpr q1)) (pow_pos (sub_pos.mpr u1) _)
  have signedGap : q * (q - 1) * (u - 1)^2 / (2*(1+q)*(1+q*u)*(u+q)) < 0 := by
    exact div_neg_of_neg_of_pos signedNumerator (by positivity)
  have gap := paired_binary_slope_gap q u qp up
  simp only [binarySlope, Real.exp_add, Real.exp_sub]
  change (1/(1+q*u) + 1/(1+q/u))/2 < 1/(1+q)
  linarith only [gap, signedGap]

/-- Exact finite odd compression from the softmax normalizer alone, for any positive step below zero stock margin. -/
theorem binary_linear_margin_compression (margin size : ℝ) (negative : margin < 0) (step : 0 < size) :
    binaryOdd margin size < size * binarySlope margin := by
  let gap := fun t : ℝ => t * binarySlope margin - binaryOdd margin t
  have derivGap (t : ℝ) : HasDerivAt gap
      (binarySlope margin - (binarySlope (margin+t) + binarySlope (margin-t))/2) t := by
    simpa [gap] using ((hasDerivAt_id t).mul_const (binarySlope margin)).sub (binary_odd_derivative margin t)
  have continuity : Continuous gap := continuous_iff_continuousAt.mpr fun t => (derivGap t).continuousAt
  have strict : StrictMonoOn gap (Set.Icc 0 size) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc _ _) continuity.continuousOn
    intro t ht
    rw [interior_Icc, Set.mem_Ioo] at ht
    rw [(derivGap t).deriv]
    exact sub_pos.mpr (binary_odd_slope_compresses margin t negative ht.1)
  have benefit := strict (show (0 : ℝ) ∈ Set.Icc 0 size from ⟨le_rfl,step.le⟩)
    (show size ∈ Set.Icc 0 size from ⟨step.le,le_rfl⟩) step
  have zero : gap 0 = 0 := by simp [gap, binaryOdd, odd]
  exact sub_pos.mp (zero ▸ benefit)

private theorem binary_margin_reflection (t : ℝ) : binaryScore t - binaryScore (-t) = t := by
  have product : 1 + Real.exp t = Real.exp t * (1 + Real.exp (-t)) := by
    rw [Real.exp_neg, mul_add, mul_one, mul_inv_cancel₀ (Real.exp_ne_zero t)]
    ring
  have logs : Real.log (1 + Real.exp t) = t + Real.log (1 + Real.exp (-t)) := by
    rw [product, Real.log_mul (Real.exp_ne_zero t) (by positivity), Real.log_exp]
  simp only [binaryScore, neg_neg]
  rw [logs]
  ring

/-- At zero stock margin, the binary odd response is exactly its linear tangent. -/
theorem binary_zero_margin_exact (t : ℝ) : binaryOdd 0 t = t * binarySlope 0 := by
  have reflected := binary_margin_reflection t
  simp only [binaryOdd, binarySlope, zero_add, zero_sub, Real.exp_zero, odd]
  rw [reflected]
  ring

/-- A positive stock margin gives expansion, rather than compression, in the same binary construction. -/
theorem binary_linear_margin_expansion (margin size : ℝ) (positive : 0 < margin) (step : 0 < size) :
    size * binarySlope margin < binaryOdd margin size := by
  have reverse := binary_linear_margin_compression (-margin) size (neg_neg_of_pos positive) step
  have reflectedSlope : binarySlope (-margin) + binarySlope margin = 1 := by
    simp only [binarySlope, Real.exp_neg]
    field_simp [Real.exp_ne_zero margin, (by positivity : 1 + Real.exp margin ≠ 0),
      (by positivity : 1 + (Real.exp margin)⁻¹ ≠ 0)]
    ring
  have reflectedOdd : binaryOdd (-margin) size + binaryOdd margin size = size := by
    unfold binaryOdd odd
    rw [show -margin + size = -(margin - size) by ring, show -margin - size = -(margin + size) by ring]
    linarith only [binary_margin_reflection (margin+size), binary_margin_reflection (margin-size)]
  have scaled := congrArg (fun x => size * x) reflectedSlope
  simp only [mul_add, mul_one] at scaled
  linarith only [reverse, reflectedOdd, scaled]

/-- Below zero stock margin the positive odd response exceeds half the margin displacement. -/
theorem binary_negative_margin_half_displacement (margin size : ℝ)
    (negative : margin < 0) (step : 0 < size) : size / 2 < binaryOdd margin size := by
  let q := Real.exp (-margin)
  let u := Real.exp size
  have qp : 0 < q := Real.exp_pos _
  have up : 0 < u := Real.exp_pos _
  have q1 : 1 < q := by simpa [q] using (Real.exp_strictMono (neg_pos.mpr negative))
  have u1 : 1 < u := by simpa [u] using (Real.exp_strictMono step)
  have product : 0 < (q-1)*(u-1) := mul_pos (sub_pos.mpr q1) (sub_pos.mpr u1)
  have advance : u < (1+q*u)/(1+q/u) := by
    rw [lt_div_iff₀ (by positivity)]
    have scale : u*(1+q/u) = u+q := by field_simp [up.ne']
    rw [scale]
    nlinarith only [product]
  have logs := Real.log_lt_log up advance
  rw [Real.log_div (by positivity) (by positivity)] at logs
  have unit : Real.log u = size := Real.log_exp size
  rw [unit] at logs
  unfold binaryOdd odd binaryScore
  rw [show -(margin + size) = -margin - size by ring,
      show -(margin - size) = -margin + size by ring, Real.exp_sub, Real.exp_add]
  change size / 2 < (-Real.log (1 + q/u) - -Real.log (1 + q*u)) / 2
  linarith only [logs]

/-- Under a positive symmetric affine binary-margin edit, finite odd response is always above half the tangent. -/
theorem binary_odd_above_half_tangent (margin size : ℝ) (step : 0 < size) :
    (size * binarySlope margin) / 2 < binaryOdd margin size := by
  have slopePos : 0 < binarySlope margin := by unfold binarySlope; positivity
  have slopeLess : binarySlope margin ≤ 1 := by
    unfold binarySlope
    exact (div_le_one (by positivity)).mpr (le_add_of_nonneg_right (Real.exp_nonneg _))
  rcases lt_trichotomy margin 0 with negative | equal | positive
  · have scaled := mul_le_mul_of_nonneg_left slopeLess step.le
    have base := binary_negative_margin_half_displacement margin size negative step
    linarith only [scaled, base]
  · rw [equal, binary_zero_margin_exact]
    have tangent := mul_pos step (by simpa [equal] using slopePos : 0 < binarySlope 0)
    linarith only [tangent]
  · have tangent := mul_pos step slopePos
    have expanded := binary_linear_margin_expansion margin size positive step
    linarith only [tangent, expanded]

end KAM.OracleRayScore

#print axioms KAM.OracleRayScore.score_odd_remainder
#print axioms KAM.OracleRayScore.score_odd_derivative
#print axioms KAM.OracleRayScore.stock_anchored_endpoints
#print axioms KAM.OracleRayScore.cubic_midpoint_remainder
#print axioms KAM.OracleRayScore.symmetric_cubic_remainder
#print axioms KAM.OracleRayScore.binary_score_derivative
#print axioms KAM.OracleRayScore.binary_odd_derivative
#print axioms KAM.OracleRayScore.binary_odd_positive
#print axioms KAM.OracleRayScore.paired_binary_slope_gap
#print axioms KAM.OracleRayScore.binary_odd_slope_compresses
#print axioms KAM.OracleRayScore.binary_linear_margin_compression
#print axioms KAM.OracleRayScore.binary_zero_margin_exact
#print axioms KAM.OracleRayScore.binary_linear_margin_expansion

#print axioms KAM.OracleRayScore.binary_negative_margin_half_displacement
#print axioms KAM.OracleRayScore.binary_odd_above_half_tangent
