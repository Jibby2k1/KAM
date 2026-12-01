import Mathlib.Geometry.Euclidean.Angle.Unoriented.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Angular sign preservation from Euclidean perturbation balls.

The radius of each ball is strictly smaller than its observed vector norm.
This gives an acute cap about each observed direction, so the arcsine bound
uses its acute branch. The dot certificate uses a strict gap to pi / 2.
-/

noncomputable section

namespace KAM.AngularDotCertificate

open scoped InnerProductSpace
open InnerProductGeometry

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private def unitDirection (x : E) : E := ‖x‖⁻¹ • x

private theorem norm_unit_direction (x : E) (nonzero : x ≠ 0) : ‖unitDirection x‖ = 1 := by
  have positive : 0 < ‖x‖ := norm_pos_iff.mpr nonzero
  rw [unitDirection, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr positive),
    inv_mul_cancel₀ positive.ne']

private def transverse (x unit : E) : E := x - ⟪x, unit⟫_ℝ • unit

private theorem unit_projection_error_sq (x unit : E) (unitNorm : ‖unit‖ = 1) :
    ‖transverse x unit‖ ^ 2 = ‖x‖ ^ 2 - ⟪x, unit⟫_ℝ ^ 2 := by
  rw [transverse, norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, unitNorm]
  simp only [mul_one, sq_abs]
  ring

private theorem norm_transverse (x unit : E) (unitNorm : ‖unit‖ = 1) :
    ‖transverse x unit‖ = ‖x‖ * Real.sin (angle x unit) := by
  have dot : ⟪x, unit⟫_ℝ = ‖x‖ * Real.cos (angle x unit) := by
    have h := cos_angle_mul_norm_mul_norm x unit
    rw [unitNorm, mul_one, mul_comm] at h
    exact h.symm
  have squared : ‖transverse x unit‖ ^ 2 = (‖x‖ * Real.sin (angle x unit)) ^ 2 := by
    rw [unit_projection_error_sq x unit unitNorm, dot]
    have trig := congrArg (fun t : ℝ => ‖x‖^2*t) (Real.sin_sq_add_cos_sq (angle x unit))
    nlinarith only [trig]
  have absolute := (sq_eq_sq_iff_abs_eq_abs _ _).mp squared
  rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (mul_nonneg (norm_nonneg x)
    (sin_angle_nonneg x unit))] at absolute
  exact absolute

private theorem dot_decomp (x unit z : E) (unitNorm : ‖unit‖ = 1) :
    ⟪x, z⟫_ℝ = ⟪x, unit⟫_ℝ * ⟪unit, z⟫_ℝ +
      ⟪transverse x unit, transverse z unit⟫_ℝ := by
  simp only [transverse, inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
    real_inner_self_eq_norm_sq, unitNorm, one_pow, mul_one]
  rw [real_inner_comm z unit]
  ring

private theorem unit_angle_triangle (x y z : E) (hx : ‖x‖ = 1) (hy : ‖y‖ = 1) (hz : ‖z‖ = 1) :
    angle x z ≤ angle x y + angle y z := by
  have dxy : Real.cos (angle x y) = ⟪x, y⟫_ℝ := by simp only [cos_angle, hx, hy, mul_one, div_one]
  have dyz : Real.cos (angle y z) = ⟪y, z⟫_ℝ := by simp only [cos_angle, hy, hz, mul_one, div_one]
  have dxz : Real.cos (angle x z) = ⟪x, z⟫_ℝ := by simp only [cos_angle, hx, hz, mul_one, div_one]
  have sx : ‖transverse x y‖ = Real.sin (angle x y) := by simpa only [hx, one_mul] using norm_transverse x y hy
  have sz : ‖transverse z y‖ = Real.sin (angle y z) := by
    simpa only [hz, one_mul, angle_comm z y] using norm_transverse z y hy
  have crossLower : -(‖transverse x y‖ * ‖transverse z y‖) ≤ ⟪transverse x y, transverse z y⟫_ℝ :=
    (neg_le_neg (abs_real_inner_le_norm _ _)).trans (neg_abs_le _)
  have cosineLower : Real.cos (angle x y + angle y z) ≤ Real.cos (angle x z) := by
    rw [Real.cos_add, dxy, dyz, dxz, ← sx, ← sz, dot_decomp x y z hy]
    linarith only [crossLower]
  by_contra! greater
  exact (not_lt_of_ge cosineLower)
    (Real.cos_lt_cos_of_nonneg_of_le_pi (add_nonneg (angle_nonneg x y) (angle_nonneg y z))
      (angle_le_pi x z) greater)

/-- The unoriented angle satisfies the triangle inequality on nonzero vectors. -/
theorem angle_triangle_of_nonzero (x y z : E) (hx : x ≠ 0) (hy : y ≠ 0) (hz : z ≠ 0) :
    angle x z ≤ angle x y + angle y z := by
  have h := unit_angle_triangle (unitDirection x) (unitDirection y) (unitDirection z)
    (norm_unit_direction x hx) (norm_unit_direction y hy) (norm_unit_direction z hz)
  simpa only [unitDirection, angle_smul_left_of_pos _ _ (inv_pos.mpr (norm_pos_iff.mpr hx)),
    angle_smul_left_of_pos _ _ (inv_pos.mpr (norm_pos_iff.mpr hy)),
    angle_smul_right_of_pos _ _ (inv_pos.mpr (norm_pos_iff.mpr hy)),
    angle_smul_right_of_pos _ _ (inv_pos.mpr (norm_pos_iff.mpr hz))] using h

theorem acute_iff_inner_positive (x y : E) (hx : x ≠ 0) (hy : y ≠ 0) :
    angle x y < Real.pi / 2 ↔ 0 < ⟪x, y⟫_ℝ := by
  have h := mul_pos (norm_pos_iff.mpr hx) (norm_pos_iff.mpr hy)
  rw [angle, Real.arccos_lt_pi_div_two, div_pos_iff_of_pos_right h]

theorem obtuse_iff_inner_negative (x y : E) (hx : x ≠ 0) (hy : y ≠ 0) :
    Real.pi / 2 < angle x y ↔ ⟪x, y⟫_ℝ < 0 := by
  have h := mul_pos (norm_pos_iff.mpr hx) (norm_pos_iff.mpr hy)
  have nonnegative : angle x y ≤ Real.pi / 2 ↔ 0 ≤ ⟪x, y⟫_ℝ := by
    rw [angle, Real.arccos_le_pi_div_two, le_div_iff₀ h, zero_mul]
  simpa only [not_le] using not_congr nonnegative

def capHalfAngle (x : E) (radius : ℝ) : ℝ := Real.arcsin (radius / ‖x‖)

private theorem norm_sub_sq_sine_radial (x y : E) :
    ‖x-y‖^2 = (‖x‖ * Real.sin (angle x y))^2 +
      (‖y‖ - ‖x‖ * Real.cos (angle x y))^2 := by
  rw [norm_sub_sq_real, ← cos_angle_mul_norm_mul_norm]
  have trig := congrArg (fun t : ℝ => ‖x‖^2*t) (Real.sin_sq_add_cos_sq (angle x y))
  nlinarith only [trig]

/-- A ball avoiding zero gives nonzero directions and an acute angular cap
whose half-angle is arcsin(radius / observed norm). -/
theorem radius_ball_angular_cap (x y : E) (radius : ℝ)
    (within : ‖y - x‖ ≤ radius) (small : radius < ‖x‖) :
    x ≠ 0 ∧ y ≠ 0 ∧ angle x y < Real.pi / 2 ∧ angle x y ≤ capHalfAngle x radius := by
  have within' : ‖x - y‖ ≤ radius := by rwa [norm_sub_rev]
  have below : ‖x - y‖ < ‖x‖ := within'.trans_lt small
  have normPositive : 0 < ‖x‖ := (norm_nonneg _).trans_lt below
  have xNe : x ≠ 0 := norm_pos_iff.mp normPositive
  have belowSq := (sq_lt_sq₀ (norm_nonneg (x-y)) (norm_nonneg x)).2 below
  rw [norm_sub_sq_real] at belowSq
  have dotPositive : 0 < ⟪x, y⟫_ℝ := by nlinarith only [belowSq, sq_nonneg ‖y‖]
  have yNe : y ≠ 0 := by
    intro zero
    rw [zero, inner_zero_right] at dotPositive
    exact (lt_irrefl 0) dotPositive
  have acute := (acute_iff_inner_positive x y xNe yNe).2 dotPositive
  refine ⟨xNe, yNe, acute, ?_⟩
  have sineSq : (‖x‖ * Real.sin (angle x y))^2 ≤ ‖x-y‖^2 := by
    rw [norm_sub_sq_sine_radial]
    exact le_add_of_nonneg_right (sq_nonneg _)
  have sineNorm := (sq_le_sq₀ (mul_nonneg (norm_nonneg x) (sin_angle_nonneg x y))
    (norm_nonneg (x-y))).1 sineSq
  have sineBound : Real.sin (angle x y) ≤ radius / ‖x‖ :=
    (le_div_iff₀ normPositive).2 (by simpa only [mul_comm] using sineNorm.trans within')
  have angleLower : -(Real.pi / 2) ≤ angle x y := by linarith [Real.pi_pos, angle_nonneg x y]
  rw [capHalfAngle, ← Real.arcsin_sin angleLower acute.le]
  exact Real.arcsin_le_arcsin sineBound

/-- Changing two nonzero directions changes their angle by at most the sum of
their respective rotations. -/
theorem angle_difference_bound (x a xTrue aTrue : E)
    (hx : x ≠ 0) (ha : a ≠ 0) (hxTrue : xTrue ≠ 0) (haTrue : aTrue ≠ 0) :
    |angle xTrue aTrue - angle x a| ≤ angle x xTrue + angle a aTrue := by
  have f1 := angle_triangle_of_nonzero xTrue x aTrue hxTrue hx haTrue
  have f2 := angle_triangle_of_nonzero x a aTrue hx ha haTrue
  have r1 := angle_triangle_of_nonzero x xTrue a hx hxTrue ha
  have r2 := angle_triangle_of_nonzero xTrue aTrue a hxTrue haTrue ha
  rw [angle_comm xTrue x] at f1
  rw [angle_comm aTrue a] at r2
  exact abs_le.2 ⟨by linarith only [r1, r2], by linarith only [f1, f2]⟩

/-- The angular clearance can also be computed from the normalized
absolute dot, without subtracting two nearby angles. -/
theorem angular_clearance_eq_arcsin_absolute_dot (x a : E) :
    |angle x a - Real.pi / 2| = Real.arcsin (|⟪x, a⟫_ℝ| / (‖x‖ * ‖a‖)) := by
  have ratioAbs : |⟪x, a⟫_ℝ / (‖x‖ * ‖a‖)| = |⟪x, a⟫_ℝ| / (‖x‖ * ‖a‖) := by
    rw [abs_div, abs_of_nonneg (mul_nonneg (norm_nonneg _) (norm_nonneg _))]
  let normalized := ⟪x, a⟫_ℝ / (‖x‖ * ‖a‖)
  rw [← ratioAbs]
  change |Real.arccos normalized - Real.pi / 2| = Real.arcsin |normalized|
  rw [Real.arccos_eq_pi_div_two_sub_arcsin]
  have clearance : Real.pi / 2 - Real.arcsin normalized - Real.pi / 2 =
      -Real.arcsin normalized := by ring
  rw [clearance, abs_neg]
  rcases le_or_gt 0 normalized with nonneg | negative
  · rw [abs_of_nonneg nonneg, abs_of_nonneg (Real.arcsin_nonneg.2 nonneg)]
  · rw [abs_of_neg negative, Real.arcsin_neg, abs_of_nonpos (Real.arcsin_nonpos.2 negative.le)]

/-- Strict separation from the observed right angle guarantees preservation
of both signs under the stated Euclidean perturbation radii. -/
theorem angular_inner_sign_certificate (x a xTrue aTrue : E) (radiusX radiusA : ℝ)
    (ballX : ‖xTrue-x‖ ≤ radiusX) (ballA : ‖aTrue-a‖ ≤ radiusA)
    (smallX : radiusX < ‖x‖) (smallA : radiusA < ‖a‖)
    (margin : capHalfAngle x radiusX + capHalfAngle a radiusA < |angle x a - Real.pi / 2|) :
    (0 < ⟪xTrue, aTrue⟫_ℝ ↔ 0 < ⟪x, a⟫_ℝ) ∧
    (⟪xTrue, aTrue⟫_ℝ < 0 ↔ ⟪x, a⟫_ℝ < 0) := by
  obtain ⟨hx, hxTrue, _, capX⟩ := radius_ball_angular_cap x xTrue radiusX ballX smallX
  obtain ⟨ha, haTrue, _, capA⟩ := radius_ball_angular_cap a aTrue radiusA ballA smallA
  have changeAngle := (angle_difference_bound x a xTrue aTrue hx ha hxTrue haTrue).trans
    (add_le_add capX capA)
  have tangent := abs_lt.mp (changeAngle.trans_lt margin)
  have rightGuard : angle x a ≠ Real.pi / 2 := by
    intro right
    rw [right, sub_self, abs_zero] at margin
    have radX := (norm_nonneg _).trans ballX
    have radA := (norm_nonneg _).trans ballA
    have capNonneg : 0 ≤ capHalfAngle x radiusX + capHalfAngle a radiusA :=
      add_nonneg (Real.arcsin_nonneg.2 (div_nonneg radX (norm_nonneg _)))
        (Real.arcsin_nonneg.2 (div_nonneg radA (norm_nonneg _)))
    exact (not_lt_of_ge capNonneg) margin
  rcases lt_or_gt_of_ne rightGuard with acute | obtuse
  · rw [abs_of_neg (sub_neg.2 acute)] at tangent
    have trueAcute : angle xTrue aTrue < Real.pi / 2 := by linarith only [tangent.2]
    have pos := (acute_iff_inner_positive x a hx ha).1 acute
    have truePos := (acute_iff_inner_positive xTrue aTrue hxTrue haTrue).1 trueAcute
    exact ⟨iff_of_true truePos pos, iff_of_false (not_lt_of_ge truePos.le) (not_lt_of_ge pos.le)⟩
  · rw [abs_of_pos (sub_pos.2 obtuse)] at tangent
    have trueObtuse : Real.pi / 2 < angle xTrue aTrue := by linarith only [tangent.1]
    have neg := (obtuse_iff_inner_negative x a hx ha).1 obtuse
    have trueNeg := (obtuse_iff_inner_negative xTrue aTrue hxTrue haTrue).1 trueObtuse
    exact ⟨iff_of_false (not_lt_of_ge trueNeg.le) (not_lt_of_ge neg.le), iff_of_true trueNeg neg⟩

/-- An orthogonal offset from the observed vector to its proposed direction
gives equality in the angular cap. -/
theorem orthogonal_tangent_attains_cap (along offset : E) (alongNe : along ≠ 0)
    (orthogonal : ⟪along, offset⟫_ℝ = 0) :
    ‖along - (along + offset)‖ = ‖offset‖ ∧
    ‖offset‖ < ‖along + offset‖ ∧
    angle (along + offset) along = capHalfAngle (along + offset) ‖offset‖ := by
  have offsetNorm : ‖along - (along + offset)‖ = ‖offset‖ := by
    rw [show along - (along + offset) = -offset by abel, norm_neg]
  have alongPos : 0 < ‖along‖ := norm_pos_iff.mpr alongNe
  have radiusSmall : ‖offset‖ < ‖along + offset‖ := by
    apply (sq_lt_sq₀ (norm_nonneg _) (norm_nonneg _)).1
    rw [norm_add_sq_real, orthogonal, mul_zero, add_zero]
    exact lt_add_of_pos_left _ (sq_pos_of_ne_zero alongPos.ne')
  obtain ⟨_, _, acute, _⟩ := radius_ball_angular_cap (along + offset) along ‖offset‖
    offsetNorm.le radiusSmall
  refine ⟨offsetNorm, radiusSmall, ?_⟩
  have dot : ⟪along + offset, along⟫_ℝ = ‖along‖^2 := by
    rw [inner_add_left, real_inner_comm along offset, orthogonal, add_zero, real_inner_self_eq_norm_sq]
  have radial : ‖along+offset‖ * Real.cos (angle (along+offset) along) = ‖along‖ := by
    apply mul_right_cancel₀ alongPos.ne'
    calc
      _ = Real.cos (angle (along+offset) along) * (‖along+offset‖ * ‖along‖) := by ring
      _ = ‖along‖^2 := (cos_angle_mul_norm_mul_norm (along+offset) along).trans dot
      _ = _ := by ring
  have square := norm_sub_sq_sine_radial (along + offset) along
  rw [radial, sub_self, zero_pow (by decide : 2 ≠ 0), add_zero,
    show along + offset - along = offset by abel] at square
  have absEq := (sq_eq_sq_iff_abs_eq_abs _ _).1 square
  rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (mul_nonneg (norm_nonneg _)
    (sin_angle_nonneg (along+offset) along))] at absEq
  have sumPos : 0 < ‖along+offset‖ := (norm_nonneg _).trans_lt radiusSmall
  have sineEq : Real.sin (angle (along+offset) along) = ‖offset‖ / ‖along+offset‖ :=
    (eq_div_iff sumPos.ne').2 (by simpa only [mul_comm] using absEq.symm)
  have angleLower : -(Real.pi / 2) ≤ angle (along+offset) along :=
    by linarith [Real.pi_pos, angle_nonneg (along+offset) along]
  rw [capHalfAngle, ← sineEq, Real.arcsin_sin angleLower acute.le]

/-- A unit-radius tangent example in the real plane. -/
theorem tangent_cap_attained_in_plane :
    ∃ x y : EuclideanSpace ℝ (Fin 2), ‖y-x‖ = 1 ∧
      (1 : ℝ) < ‖x‖ ∧ angle x y = capHalfAngle x 1 := by
  let along : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 1
  let offset : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 1
  have alongNe : along ≠ 0 := by simp [along, EuclideanSpace.single_eq_zero_iff]
  have offsetNorm : ‖offset‖ = 1 := by simp [offset, EuclideanSpace.norm_single]
  have orthogonal : ⟪along, offset⟫_ℝ = 0 := by
    norm_num [along, offset, EuclideanSpace.inner_single_left, EuclideanSpace.single_apply]
  refine ⟨along+offset, along, ?_⟩
  simpa only [offsetNorm] using orthogonal_tangent_attains_cap along offset alongNe orthogonal

end KAM.AngularDotCertificate
