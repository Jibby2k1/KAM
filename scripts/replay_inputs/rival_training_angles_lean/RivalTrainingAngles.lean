import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped RealInnerProductSpace

namespace KAM.RivalTrainingAngles

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A matched pair of descent vectors can share almost all of its direction despite a nonzero difference. -/
theorem common_contrast_geometry (common contrast : E) :
    ⟪common + contrast, common - contrast⟫ = ‖common‖ ^ 2 - ‖contrast‖ ^ 2 ∧
      ‖common + contrast‖ ^ 2 = ‖common‖ ^ 2 + ‖contrast‖ ^ 2 + 2 * ⟪common, contrast⟫ ∧
      ‖common - contrast‖ ^ 2 = ‖common‖ ^ 2 + ‖contrast‖ ^ 2 - 2 * ⟪common, contrast⟫ := by
  refine ⟨?_, ?_, ?_⟩
  · rw [inner_add_left]
    simp only [inner_sub_right, real_inner_self_eq_norm_sq, real_inner_comm common contrast]
    ring
  · rw [norm_add_sq_real]
    ring
  · rw [norm_sub_sq_real]
    ring

/-- The radius-matched displacement is controlled only by the angle between the directions. -/
theorem normalized_direction_gap (a b : E) (r : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) (hr : 0 ≤ r) :
    ‖(r / ‖a‖) • a - (r / ‖b‖) • b‖ ^ 2 =
      2 * r ^ 2 * (1 - ⟪a,b⟫ / (‖a‖ * ‖b‖)) := by
  have an := norm_pos_iff.mpr ha
  have bn := norm_pos_iff.mpr hb
  have ra : 0 ≤ r / ‖a‖ := div_nonneg hr an.le
  have rb : 0 ≤ r / ‖b‖ := div_nonneg hr bn.le
  rw [norm_sub_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg ra, abs_of_nonneg rb, div_mul_cancel₀ _ an.ne', div_mul_cancel₀ _ bn.ne',
      real_inner_smul_left, real_inner_smul_right]
  field_simp [an.ne', bn.ne']
  ring

/-- A held score direction sees at most the norm of the normalized edit difference times its own length. -/
theorem margin_change_from_angle (a b test : E) (r : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) (hr : 0 ≤ r) :
    (⟪test, (r / ‖a‖) • a⟫ - ⟪test, (r / ‖b‖) • b⟫) ^ 2 ≤
      ‖test‖ ^ 2 * (2 * r ^ 2 * (1 - ⟪a,b⟫ / (‖a‖ * ‖b‖))) := by
  rw [← inner_sub_right, ← normalized_direction_gap a b r ha hb hr]
  let residual := (r / ‖a‖) • a - (r / ‖b‖) • b
  change ⟪test, residual⟫ ^ 2 ≤ ‖test‖ ^ 2 * ‖residual‖ ^ 2
  have h := abs_real_inner_le_norm test residual
  rw [← sq_abs ⟪test, residual⟫, ← mul_pow]
  nlinarith [abs_nonneg ⟪test, residual⟫]

/-- The support point of the initial tangent enforces a quadratic directional cost on the ball. -/
theorem support_point_distance (g x : E) (r : ℝ)
    (hg : g ≠ 0) (hr : 0 ≤ r) (hx : ‖x‖ ≤ r) :
    let p := (-r / ‖g‖) • g
    ‖x - p‖ ^ 2 ≤ (2 * r / ‖g‖) * ⟪g, x - p⟫ := by
  dsimp
  have hgp := norm_pos_iff.mpr hg
  have hcoeff : 0 ≤ r / ‖g‖ := div_nonneg hr hgp.le
  have hsquare : ‖x‖ ^ 2 ≤ r ^ 2 := by nlinarith [norm_nonneg x]
  have pnorm : ‖(-r / ‖g‖) • g‖ = r := by
    rw [norm_smul, Real.norm_eq_abs, neg_div, abs_neg, abs_of_nonneg hcoeff, div_mul_cancel₀ _ hgp.ne']
  have pinner : ⟪g, (-r / ‖g‖) • g⟫ = -(r * ‖g‖) := by
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp [hgp.ne']
  rw [norm_sub_sq_real, pnorm, real_inner_smul_right, real_inner_comm g x, inner_sub_right, pinner]
  calc
    ‖x‖ ^ 2 - 2 * (-r / ‖g‖ * ⟪g,x⟫) + r ^ 2 ≤
        r ^ 2 - 2 * (-r / ‖g‖ * ⟪g,x⟫) + r ^ 2 := by linarith
    _ = 2 * r / ‖g‖ * (⟪g,x⟫ - -(r * ‖g‖)) := by
      field_simp [hgp.ne']
      ring

/-- A tangent lower bound, smooth upper value at its support point, and a solver gap control angle error. -/
theorem smooth_objective_direction (f : E → ℝ) (g x : E) (r L ε : ℝ)
    (hg : g ≠ 0) (hr : 0 ≤ r) (hx : ‖x‖ ≤ r)
    (hLower : f 0 + ⟪g,x⟫ ≤ f x)
    (hUpper : f ((-r / ‖g‖) • g) ≤
      f 0 + ⟪g, (-r / ‖g‖) • g⟫ + L * r ^ 2 / 2)
    (hFit : f x ≤ f ((-r / ‖g‖) • g) + ε) :
    ‖x - (-r / ‖g‖) • g‖ ^ 2 ≤ (2 * r / ‖g‖) * (L * r ^ 2 / 2 + ε) := by
  have hdiff : ⟪g, x - (-r / ‖g‖) • g⟫ ≤ L * r ^ 2 / 2 + ε := by
    rw [inner_sub_right]
    linarith
  have hscale : 0 ≤ 2 * r / ‖g‖ := div_nonneg (by positivity) (norm_nonneg _)
  exact (support_point_distance g x r hg hr hx).trans (mul_le_mul_of_nonneg_left hdiff hscale)

/-- At the initial linear support point only the tangential part contributes to the gap to first order. -/
theorem tangent_proxy_gap (normal tangent : E) (r amplitude : ℝ)
    (hn : ‖normal‖ = 1) (horth : ⟪normal,tangent⟫ = 0) (hamp : 0 < amplitude) :
    let g := (-amplitude) • normal + tangent
    r * ‖g‖ + ⟪g, r • normal⟫ =
      r * ‖tangent‖ ^ 2 / (‖g‖ + amplitude) := by
  dsimp
  let g := (-amplitude) • normal + tangent
  have hp : 0 < ‖g‖ + amplitude := by linarith [norm_nonneg g]
  have hnn : ⟪normal,normal⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hn, one_pow]
  have hProjection : ⟪g,r • normal⟫ = -r * amplitude := by
    dsimp [g]
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_right, real_inner_smul_right,
      real_inner_comm normal tangent, horth, hnn]
    ring
  have hNorm : ‖g‖ ^ 2 = amplitude ^ 2 + ‖tangent‖ ^ 2 := by
    dsimp [g]
    rw [norm_add_sq_real, norm_smul, real_inner_smul_left, horth, hn, mul_one,
        Real.norm_eq_abs, abs_neg, abs_of_pos hamp]
    ring
  change r * ‖g‖ + ⟪g,r • normal⟫ = _
  rw [hProjection]
  apply (eq_div_iff hp.ne').mpr
  nlinarith [congrArg (fun v : ℝ => r * v) hNorm]

end KAM.RivalTrainingAngles
