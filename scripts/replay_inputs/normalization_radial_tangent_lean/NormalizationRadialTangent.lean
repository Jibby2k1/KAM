import BlockNormalizationVJP
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

namespace KAM.NormalizationRadialTangent

open scoped BigOperators
open BlockNormalizationVJP (dot sqNorm)

noncomputable section

variable {I J : Type*} [Fintype I] [Fintype J]

/-- The Euclidean radius of a finite real coordinate vector. -/
def euclideanRadius (z : I → ℝ) : ℝ := Real.sqrt (sqNorm z)

def scale (s : ℝ) (z : I → ℝ) : I → ℝ := fun i => s * z i

def radialPart (z v : I → ℝ) : I → ℝ := scale (dot z v / sqNorm z) z

def tangentPart (z v : I → ℝ) : I → ℝ := v - radialPart z v

def stockVJP (z v : I → ℝ) (i : I) : ℝ :=
  v i / euclideanRadius z - z i * dot z v / (euclideanRadius z)^3

def rawStep (z w : I → ℝ) (t : ℝ) : I → ℝ := fun i => z i + t * w i

def normalizedAlong (floor : ℝ) (z w : I → ℝ) (i : I) (t : ℝ) : ℝ :=
  rawStep z w t i / max (euclideanRadius (rawStep z w t)) floor

def append (z0 : I → ℝ) (z1 : J → ℝ) : I ⊕ J → ℝ := Sum.elim z0 z1

def offDiagonal (z0 v0 : I → ℝ) (z1 v1 : J → ℝ) : I ⊕ J → ℝ :=
  let r := euclideanRadius (append z0 z1)
  append (BlockNormalizationVJP.crossVJP (dot v1 z1) r z0)
    (BlockNormalizationVJP.crossVJP (dot v0 z0) r z1)

private theorem dot_comm (a b : I → ℝ) : dot a b = dot b a := by
  simp [dot, mul_comm]

private theorem dot_self (a : I → ℝ) : dot a a = sqNorm a := by
  simp [dot, sqNorm, pow_two]

private theorem dot_add_right (z a b : I → ℝ) : dot z (a+b) = dot z a + dot z b := by
  simp [dot, mul_add, Finset.sum_add_distrib]

private theorem dot_sub_right (z a b : I → ℝ) : dot z (a-b) = dot z a - dot z b := by
  simp [dot, mul_sub, Finset.sum_sub_distrib]

private theorem dot_scale_right (z a : I → ℝ) (s : ℝ) : dot z (scale s a) = s * dot z a := by
  simp only [dot, scale, Finset.mul_sum]
  congr 1
  ext i
  ring

private theorem dot_scale_left (z a : I → ℝ) (s : ℝ) : dot (scale s z) a = s * dot z a := by
  rw [dot_comm, dot_scale_right, dot_comm a z]

private theorem dot_scale_cancel (z : I → ℝ) (s : ℝ) :
    dot z (scale s z) = s * sqNorm z := by
  rw [dot_scale_right, dot_self]

private theorem dot_zero_right (z : I → ℝ) : dot z 0 = 0 := by simp [dot]

omit [Fintype I] in
private theorem scale_sub (a : ℝ) (z v : I → ℝ) : scale a (z-v) = scale a z - scale a v := by
  ext i
  simp [scale, mul_sub]

omit [Fintype I] in
private theorem scale_add (a : ℝ) (z v : I → ℝ) : scale a (z+v) = scale a z + scale a v := by
  ext i
  simp [scale, mul_add]

private theorem norm_square (z : I → ℝ) : (euclideanRadius z)^2 = sqNorm z :=
  Real.sq_sqrt (BlockNormalizationVJP.sqNorm_nonnegative z)

private theorem positiveSq {z : I → ℝ} (hr : 0 < euclideanRadius z) : 0 < sqNorm z :=
  Real.sqrt_pos.mp hr

private theorem dot_append (a b : I → ℝ) (c d : J → ℝ) :
    dot (append a c) (append b d) = dot a b + dot c d := by
  unfold dot
  rw [Fintype.sum_sum_type]
  rfl

/-- Orthogonal projection leaves all radial pairing in the radial component. -/
theorem radial_pairing (z v : I → ℝ) (hz : 0 < sqNorm z) :
    dot z (radialPart z v) = dot z v := by
  rw [radialPart, dot_scale_cancel]
  exact div_mul_cancel₀ _ hz.ne'

theorem tangent_pairing_zero (z v : I → ℝ) (hz : 0 < sqNorm z) :
    dot z (tangentPart z v) = 0 := by
  rw [tangentPart, dot_sub_right, radial_pairing z v hz, sub_self]

theorem radial_tangent_sum (z v : I → ℝ) :
    v = tangentPart z v + radialPart z v := by
  unfold tangentPart
  exact (sub_add_cancel _ _).symm

theorem radial_tangent_orthogonal (z v : I → ℝ) (hz : 0 < sqNorm z) :
    dot (radialPart z v) (tangentPart z v) = 0 := by
  rw [radialPart, dot_scale_left, tangent_pairing_zero z v hz, mul_zero]

theorem orthogonal_norm_decomposition (z v : I → ℝ) (hz : 0 < sqNorm z) :
    sqNorm v = sqNorm (tangentPart z v) + (dot z v)^2 / sqNorm z := by
  have pythagoras := BlockNormalizationVJP.moved_square_expansion (tangentPart z v) (radialPart z v) 1
  have orth := dot_comm (tangentPart z v) (radialPart z v)
  rw [radial_tangent_orthogonal z v hz] at orth
  rw [orth] at pythagoras
  have step : (fun i => tangentPart z v i + 1 * radialPart z v i) = v := by
    ext i
    simpa only [one_mul, Pi.add_apply] using congrFun (radial_tangent_sum z v).symm i
  rw [step] at pythagoras
  have p : sqNorm v = sqNorm (tangentPart z v) + sqNorm (radialPart z v) := by
    simpa using pythagoras
  rw [p]
  congr 1
  rw [← dot_self, radialPart, dot_scale_left, dot_scale_right, dot_self]
  field_simp

theorem tangent_projection_fixes_tangent (z v : I → ℝ) (hv : dot z v = 0) :
    tangentPart z v = v := by
  ext i
  simp [tangentPart, radialPart, scale, hv]

theorem tangent_projection_annihilates_radial (z : I → ℝ) (s : ℝ) (hz : 0 < sqNorm z) :
    tangentPart z (scale s z) = 0 := by
  ext i
  simp [tangentPart, radialPart, scale, dot_scale_cancel, hz.ne']

theorem stock_is_scaled_tangent (z v : I → ℝ) (hr : 0 < euclideanRadius z) :
    stockVJP z v = scale (euclideanRadius z)⁻¹ (tangentPart z v) := by
  ext i
  simp only [stockVJP, tangentPart, radialPart, scale, Pi.sub_apply]
  rw [← norm_square z]
  field_simp

/-- Above the clamp the ordinary whole normalization VJP lies in the tangent hyperplane. -/
theorem stock_vjp_is_tangent (z v : I → ℝ) (hr : 0 < euclideanRadius z) :
    dot z (stockVJP z v) = 0 := by
  rw [stock_is_scaled_tangent z v hr, dot_scale_right, tangent_pairing_zero z v (positiveSq hr), mul_zero]

/-- The off-block VJP is the sum of the two cross terms from the common denominator. -/
theorem off_diagonal_radial_pairing (z0 v0 : I → ℝ) (z1 v1 : J → ℝ) :
    dot (append z0 z1) (offDiagonal z0 v0 z1 v1)
      = -(sqNorm z0 * dot v1 z1 + sqNorm z1 * dot v0 z0)
        / (euclideanRadius (append z0 z1))^3 := by
  unfold offDiagonal
  rw [dot_append, dot_comm z0, BlockNormalizationVJP.cross_vjp_contracts_to_directional,
      dot_comm z1, BlockNormalizationVJP.cross_vjp_contracts_to_directional,
      dot_self, dot_self]
  ring


private theorem sqNorm_append (z0 : I → ℝ) (z1 : J → ℝ) :
    sqNorm (append z0 z1) = sqNorm z0 + sqNorm z1 := by
  rw [← dot_self, dot_append, dot_self, dot_self]

private theorem sqNorm_scale (s : ℝ) (z : I → ℝ) : sqNorm (scale s z) = s^2 * sqNorm z := by
  rw [← dot_self, dot_scale_left, dot_scale_right, dot_self]
  ring


private theorem radius_scale_positive (z : I → ℝ) (s : ℝ) (hs : 0 < s) :
    euclideanRadius (scale s z) = s * euclideanRadius z := by
  unfold euclideanRadius
  rw [sqNorm_scale, Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq hs.le]

theorem positive_scale_leaves_feature_unchanged (floor s : ℝ) (z : I → ℝ) (i : I)
    (hfloor : 0 ≤ floor) (hs : 0 < s) (h1 : floor < euclideanRadius z)
    (h2 : floor < euclideanRadius (scale s z)) :
    scale s z i / max (euclideanRadius (scale s z)) floor
      = z i / max (euclideanRadius z) floor := by
  rw [max_eq_left h1.le, max_eq_left h2.le, radius_scale_positive z s hs]
  have hr : 0 < euclideanRadius z := hfloor.trans_lt h1
  unfold scale
  field_simp

theorem tangent_projection_invariant_rescaling (z w : I → ℝ) (s : ℝ)
    (hz : 0 < sqNorm z) (hs : s ≠ 0) :
    tangentPart (scale s z) w = tangentPart z w := by
  ext i
  simp only [tangentPart, radialPart, Pi.sub_apply, dot_scale_left, sqNorm_scale, scale]
  field_simp

theorem stock_vjp_inverse_scale (z v : I → ℝ) (s : ℝ)
    (hz : 0 < euclideanRadius z) (hs : 0 < s) :
    stockVJP (scale s z) v = scale s⁻¹ (stockVJP z v) := by
  have hn : 0 < euclideanRadius (scale s z) := by
    rw [radius_scale_positive z s hs]
    exact mul_pos hs hz
  rw [stock_is_scaled_tangent (scale s z) v hn, stock_is_scaled_tangent z v hz,
      tangent_projection_invariant_rescaling z v s (positiveSq hz) hs.ne',
      radius_scale_positive z s hs]
  ext i
  simp only [scale, mul_inv_rev]
  ring

/-- The untouched cross VJP is purely radial when the two contractions agree. -/
theorem off_diagonal_equal_contractions_radial
    (z0 v0 : I → ℝ) (z1 v1 : J → ℝ) (same : dot v0 z0 = dot v1 z1) :
    offDiagonal z0 v0 z1 v1 =
      scale (-(dot v0 z0)/(euclideanRadius (append z0 z1))^3) (append z0 z1) := by
  funext i
  cases i <;> simp [offDiagonal, append, scale, BlockNormalizationVJP.crossVJP, ← same]
  all_goals ring

private theorem off_diagonal_tangent_components (z0 v0 : I → ℝ) (z1 v1 : J → ℝ)
    (hr : 0 < euclideanRadius (append z0 z1)) :
    let z := append z0 z1
    let d := (euclideanRadius z)^3 * sqNorm z
    tangentPart z (offDiagonal z0 v0 z1 v1) =
      append (scale (sqNorm z1 * (dot v0 z0 - dot v1 z1) / d) z0)
        (scale (sqNorm z0 * (dot v1 z1 - dot v0 z0) / d) z1) := by
  dsimp only
  have hz := positiveSq hr
  have core : ∀ a b p q r : ℝ, r ≠ 0 → a+b ≠ 0 →
      -(q/r^3) - (-(a*q+b*p)/r^3)/(a+b) = b*(p-q)/(r^3*(a+b)) := by
    intro a b p q r hr' hsum
    field_simp
    ring
  have addEnergy : sqNorm z0 + sqNorm z1 ≠ 0 := by
    rw [← sqNorm_append z0 z1]
    exact hz.ne'
  funext i
  simp only [tangentPart, radialPart, Pi.sub_apply, scale,
      off_diagonal_radial_pairing, sqNorm_append]
  let a := sqNorm z0
  let b := sqNorm z1
  let p := dot v0 z0
  let q := dot v1 z1
  let r := euclideanRadius (append z0 z1)
  cases i with
  | inl i =>
    change -(q*z0 i)/r^3 - (-(a*q+b*p)/r^3/(a+b))*z0 i = (b*(p-q)/(r^3*(a+b)))*z0 i
    have h := core a b p q r hr.ne' addEnergy
    calc
      _ = (-(q/r^3) - (-(a*q+b*p)/r^3)/(a+b))*z0 i := by ring
      _ = _ := by rw [h]
  | inr i =>
    change -(p*z1 i)/r^3 - (-(a*q+b*p)/r^3/(a+b))*z1 i = (a*(q-p)/(r^3*(a+b)))*z1 i
    have swapEnergy : b+a ≠ 0 := by
      rwa [add_comm b a]
    have h := core b a q p r hr.ne' swapEnergy
    rw [add_comm b a, add_comm (b*p)] at h
    calc
      _ = (-(p/r^3) - (-(a*q+b*p)/r^3)/(a+b))*z1 i := by ring
      _ = _ := by rw [h]

/-- The energies of the two orthogonal cross-gradient components. -/
theorem off_diagonal_projected_energies (z0 v0 : I → ℝ) (z1 v1 : J → ℝ)
    (hr : 0 < euclideanRadius (append z0 z1)) :
    let z := append z0 z1
    let r := euclideanRadius z
    let A := sqNorm z0
    let B := sqNorm z1
    let p := dot v0 z0
    let q := dot v1 z1
    let c := offDiagonal z0 v0 z1 v1
    sqNorm (radialPart z c) = (A*q+B*p)^2/r^8 ∧
      sqNorm (tangentPart z c) = A*B*(p-q)^2/r^8 := by
  dsimp only
  have hz := positiveSq hr
  constructor
  · rw [radialPart, sqNorm_scale, off_diagonal_radial_pairing, ← norm_square (append z0 z1)]
    field_simp
  · rw [off_diagonal_tangent_components z0 v0 z1 v1 hr, sqNorm_append, sqNorm_scale, sqNorm_scale]
    calc
      _ = sqNorm z0 * sqNorm z1 * (dot v0 z0 - dot v1 z1)^2 /
          ((euclideanRadius (append z0 z1))^6 * sqNorm (append z0 z1)) := by
        field_simp
        rw [sqNorm_append]
        ring
      _ = _ := by
        rw [← norm_square (append z0 z1)]
        ring

/-- A detached norm-restoration multiplier scales any radial leakage. -/
theorem raw_cross_edit_pairing (z g c : I → ℝ) (a e : ℝ) (hg : dot z g = 0) :
    dot z (scale e (g + scale a c)) = (e*a) * dot z c := by
  rw [dot_scale_right, dot_add_right, hg, zero_add, dot_scale_right, mul_assoc]

theorem tangent_only_edit_preserves_gauge (z g c : I → ℝ) (a e : ℝ)
    (hg : dot z g = 0) (hz : 0 < sqNorm z) :
    dot z (scale e (g + scale a (tangentPart z c))) = 0 := by
  rw [raw_cross_edit_pairing z g _ a e hg, tangent_pairing_zero z c hz, mul_zero]

theorem positive_restoration_preserves_radial_sign (z g c : I → ℝ) (a e : ℝ)
    (hg : dot z g = 0) (ha : 0 < a) (he : 0 < e) :
    (0 < dot z (scale e (g + scale a c)) ↔ 0 < dot z c) ∧
    (dot z (scale e (g + scale a c)) < 0 ↔ dot z c < 0) := by
  rw [raw_cross_edit_pairing z g c a e hg]
  have h : 0 < e*a := mul_pos he ha
  constructor
  · simpa using (mul_pos_iff_of_pos_left h (b := dot z c))
  · simpa only [mul_neg, neg_pos] using (mul_pos_iff_of_pos_left h (b := -dot z c))

theorem raw_step_norm_change (z w : I → ℝ) (η : ℝ) :
    sqNorm (rawStep z w (-η)) - sqNorm z = η * (η * sqNorm w - 2 * dot z w) := by
  unfold rawStep
  rw [BlockNormalizationVJP.moved_square_expansion]
  ring

theorem raw_step_strict_radius_shrink_iff (z w : I → ℝ) (η : ℝ) (hη : 0 < η) :
    sqNorm (rawStep z w (-η)) < sqNorm z ↔ η * sqNorm w < 2 * dot z w := by
  have h := raw_step_norm_change z w η
  constructor <;> intro h1
  · have hp : η * (η * sqNorm w - 2 * dot z w) < 0 := by linarith
    have pos : 0 < η * -(η * sqNorm w - 2 * dot z w) := by
      rw [mul_neg, neg_pos]
      exact hp
    have h2 : η * sqNorm w - 2 * dot z w < 0 :=
      neg_pos.mp ((mul_pos_iff_of_pos_left hη).mp pos)
    linarith
  · have hp : η * (η * sqNorm w - 2 * dot z w) < 0 :=
      mul_neg_of_pos_of_neg hη (sub_neg.mpr h1)
    linarith

theorem tangent_raw_step_norm_change_second_order (z w : I → ℝ) (η : ℝ) (hw : dot z w = 0) :
    sqNorm (rawStep z w (-η)) - sqNorm z = η^2 * sqNorm w := by
  rw [raw_step_norm_change z w η, hw]
  ring

private theorem origin_radius (z w : I → ℝ) :
    BlockNormalizationVJP.radius 0 z w 0 = euclideanRadius z := by
  simp [BlockNormalizationVJP.radius, BlockNormalizationVJP.energy, euclideanRadius]

private theorem path_radius (z w : I → ℝ) (t : ℝ) :
    BlockNormalizationVJP.radius 0 z w t = euclideanRadius (rawStep z w t) := by
  unfold BlockNormalizationVJP.radius BlockNormalizationVJP.energy euclideanRadius rawStep
  rw [BlockNormalizationVJP.moved_square_expansion, zero_add]

/-- True derivative of an actual raw-coordinate step with clamp inactive locally. -/
theorem exact_clamped_raw_step_derivative (floor : ℝ) (z w : I → ℝ) (i : I)
    (hfloor : 0 ≤ floor) (habove : floor < euclideanRadius z) :
    HasDerivAt (normalizedAlong floor z w i) (stockVJP z w i) 0 := by
  have hrad : 0 < euclideanRadius z := hfloor.trans_lt habove
  have hp : 0 < BlockNormalizationVJP.radius 0 z w 0 := by rwa [origin_radius]
  have num : HasDerivAt (fun t : ℝ => z i + t*w i) (w i) 0 := by
    have h := (hasDerivAt_const (0 : ℝ) (z i)).add ((hasDerivAt_id (0 : ℝ)).mul_const (w i))
    change HasDerivAt (fun t : ℝ => z i + t*w i) (0+(1*w i)) 0 at h
    simpa only [one_mul, zero_add] using h
  have quotient := num.div (BlockNormalizationVJP.radius_derivative_zero 0 z w hp) hp.ne'
  have hq : HasDerivAt (fun t => (z i+t*w i) / BlockNormalizationVJP.radius 0 z w t)
      (stockVJP z w i) 0 := by
    convert quotient using 1
    simp only [stockVJP, origin_radius, zero_mul, add_zero]
    field_simp
  apply hq.congr_of_eventuallyEq
  have near := (continuousAt_const : ContinuousAt (fun _ : ℝ => floor) 0).eventually_lt
    (BlockNormalizationVJP.continuous_radius 0 z w).continuousAt
    (show floor < BlockNormalizationVJP.radius 0 z w 0 by rwa [origin_radius])
  filter_upwards [near] with t ht
  have hh : floor ≤ BlockNormalizationVJP.radius 0 z w t := ht.le
  simp only [normalizedAlong, rawStep, ← path_radius z w, max_eq_left hh]

theorem raw_radial_motion_has_zero_feature_derivative (floor : ℝ) (z : I → ℝ) (s : ℝ) (i : I)
    (hfloor : 0 ≤ floor) (habove : floor < euclideanRadius z) :
    HasDerivAt (normalizedAlong floor z (scale s z) i) 0 0 := by
  have h := exact_clamped_raw_step_derivative floor z (scale s z) i hfloor habove
  rw [stock_is_scaled_tangent z _ (hfloor.trans_lt habove),
      tangent_projection_annihilates_radial z s (positiveSq (hfloor.trans_lt habove))] at h
  simpa [scale] using h

/-- The raw and projected directions have the same normalized first derivative. -/
theorem matched_tangent_derivative (floor : ℝ) (z w : I → ℝ) (i : I)
    (hfloor : 0 ≤ floor) (habove : floor < euclideanRadius z) :
    HasDerivAt (normalizedAlong floor z w i) (stockVJP z w i) 0 ∧
    HasDerivAt (normalizedAlong floor z (tangentPart z w) i) (stockVJP z w i) 0 := by
  have hr := hfloor.trans_lt habove
  have h1 := exact_clamped_raw_step_derivative floor z w i hfloor habove
  have h2 := exact_clamped_raw_step_derivative floor z (tangentPart z w) i hfloor habove
  refine ⟨h1, ?_⟩
  rw [stock_is_scaled_tangent z (tangentPart z w) hr,
      tangent_projection_fixes_tangent z _ (tangent_pairing_zero z w (positiveSq hr))] at h2
  rwa [stock_is_scaled_tangent z w hr]


/-- The two closed-form contractions identify the true reverse-mode vector. -/
theorem stock_jvp_vjp_symmetry (z v w : I → ℝ) (hr : 0 < euclideanRadius z) :
    dot v (stockVJP z w) = dot (stockVJP z v) w := by
  rw [dot_comm (stockVJP z v) w, stock_is_scaled_tangent z w hr,
      stock_is_scaled_tangent z v hr, dot_scale_right, dot_scale_right]
  congr 1
  rw [tangentPart, tangentPart, dot_sub_right, dot_sub_right, radialPart, radialPart,
      dot_scale_right, dot_scale_right, dot_comm v z, dot_comm w z, dot_comm w v]
  ring


/-- Below the clamp, the actual raw-direction derivative uses a fixed denominator. -/
theorem exact_clamped_raw_step_derivative_below (floor : ℝ) (z w : I → ℝ) (i : I)
    (hbelow : euclideanRadius z < floor) :
    HasDerivAt (normalizedAlong floor z w i) (w i / floor) 0 := by
  have num : HasDerivAt (fun t : ℝ => z i + t*w i) (w i) 0 := by
    have h := (hasDerivAt_const (0 : ℝ) (z i)).add ((hasDerivAt_id (0 : ℝ)).mul_const (w i))
    change HasDerivAt (fun t : ℝ => z i + t*w i) (0+(1*w i)) 0 at h
    simpa only [one_mul, zero_add] using h
  apply (num.div_const floor).congr_of_eventuallyEq
  have near := (BlockNormalizationVJP.continuous_radius 0 z w).continuousAt.eventually_lt
    (continuousAt_const : ContinuousAt (fun _ : ℝ => floor) 0)
    (show BlockNormalizationVJP.radius 0 z w 0 < floor by rwa [origin_radius])
  filter_upwards [near] with t ht
  have hh : BlockNormalizationVJP.radius 0 z w t ≤ floor := ht.le
  simp only [normalizedAlong, rawStep, ← path_radius z w, max_eq_right hh]

theorem raw_radius_derivative (z w : I → ℝ) (hr : 0 < euclideanRadius z) :
    HasDerivAt (fun t => euclideanRadius (rawStep z w t))
      (dot z w / euclideanRadius z) 0 := by
  have hr0 : 0 < BlockNormalizationVJP.radius 0 z w 0 := by rwa [origin_radius]
  have actual := BlockNormalizationVJP.radius_derivative_zero 0 z w hr0
  rw [origin_radius] at actual
  have func : BlockNormalizationVJP.radius 0 z w = fun t => euclideanRadius (rawStep z w t) :=
    funext (path_radius z w)
  rwa [func] at actual

/-- The normalized cotangent read differentiated on the exact raw-vector path. -/
theorem actual_cotangent_vjp (floor : ℝ) (z v w : I → ℝ)
    (hfloor : 0 ≤ floor) (habove : floor < euclideanRadius z) :
    HasDerivAt (fun t => ∑ i, v i * normalizedAlong floor z w i t)
      (dot (stockVJP z v) w) 0 := by
  rw [← stock_jvp_vjp_symmetry z v w (hfloor.trans_lt habove)]
  unfold dot
  exact HasDerivAt.fun_sum fun i _ =>
    (exact_clamped_raw_step_derivative floor z w i hfloor habove).const_mul (v i)

/-- Same detached strength and multiplier make the tangent edit the exact
orthogonal projection of the original edit. -/
theorem raw_and_tangent_edits_share_tangent_projection (z g c : I → ℝ) (a e : ℝ)
    (hg : dot z g = 0) :
    tangentPart z (scale e (g + scale a c))
      = scale e (g + scale a (tangentPart z c)) := by
  ext i
  simp only [tangentPart, Pi.sub_apply, radialPart, raw_cross_edit_pairing z g c a e hg,
    scale, Pi.add_apply]
  ring

theorem matched_cross_edits_same_first_order_feature (floor : ℝ) (z g c : I → ℝ)
    (a e : ℝ) (i : I) (hg : dot z g = 0)
    (hfloor : 0 ≤ floor) (habove : floor < euclideanRadius z) :
    HasDerivAt (normalizedAlong floor z (scale e (g + scale a c)) i)
        (stockVJP z (scale e (g + scale a c)) i) 0 ∧
    HasDerivAt (normalizedAlong floor z (scale e (g + scale a (tangentPart z c))) i)
        (stockVJP z (scale e (g + scale a c)) i) 0 := by
  have h := matched_tangent_derivative floor z (scale e (g + scale a c)) i hfloor habove
  simpa only [raw_and_tangent_edits_share_tangent_projection z g c a e hg] using h

omit [Fintype I] in
/-- Curvature changes the finite tangent step size on a mixed radial/tangent ray. -/
theorem mixed_step_reparameterization (z c : I → ℝ) (ρ t : ℝ)
    (h : 1+t*ρ ≠ 0) :
    rawStep z (c + scale ρ z) t = scale (1+t*ρ) (rawStep z c (t/(1+t*ρ))) := by
  ext i
  simp only [rawStep, scale, Pi.add_apply]
  field_simp [h]
  ring


/-- Exact finite normalized equivalence holds at the rescaled tangent step
when the radial multiplier is positive and both endpoints stay unclamped. -/
theorem mixed_positive_step_normalized_reparameterization (floor : ℝ) (z c : I → ℝ)
    (ρ t : ℝ) (i : I) (hfloor : 0 ≤ floor) (hscale : 0 < 1+t*ρ)
    (ha : floor < euclideanRadius (rawStep z (c + scale ρ z) t))
    (hb : floor < euclideanRadius (rawStep z c (t/(1+t*ρ)))) :
    normalizedAlong floor z (c + scale ρ z) i t
      = normalizedAlong floor z c i (t/(1+t*ρ)) := by
  have factored := mixed_step_reparameterization z c ρ t hscale.ne'
  rw [factored] at ha
  unfold normalizedAlong
  rw [factored]
  exact positive_scale_leaves_feature_unchanged floor _ _ i hfloor hscale hb ha

/-- A symmetric shared-output metric preserves the tangent hyperplane when
the base radial vector is an eigenvector. -/
theorem symmetric_metric_preserves_tangent_for_radial_eigenvector
    (z w : I → ℝ) (A : (I → ℝ) → (I → ℝ)) (a : ℝ)
    (symm : ∀ p q, dot p (A q) = dot (A p) q)
    (eigen : A z = scale a z) (hw : dot z w = 0) :
    dot z (A w) = 0 := by
  rw [symm, eigen, dot_scale_left, hw, mul_zero]

/-- A nonzero tangential component of a symmetric metric's radial image
constructs a tangent input with a strictly positive radial output. -/
theorem symmetric_metric_radial_leakage_witness
    (z : I → ℝ) (A : (I → ℝ) → (I → ℝ))
    (symm : ∀ p q, dot p (A q) = dot (A p) q)
    (hz : 0 < sqNorm z) :
    dot z (tangentPart z (A z)) = 0 ∧
    dot z (A (tangentPart z (A z))) = sqNorm (tangentPart z (A z)) := by
  refine ⟨tangent_pairing_zero z (A z) hz, ?_⟩
  rw [symm]
  conv_lhs => lhs; rw [radial_tangent_sum z (A z)]
  rw [dot_comm, dot_add_right, dot_self,
      dot_comm (tangentPart z (A z)) (radialPart z (A z)),
      radial_tangent_orthogonal z (A z) hz, add_zero]


def forwardMap (map : I → J → ℝ) (x : J → ℝ) (i : I) : ℝ :=
  ∑ k, map i k * x k

def transposeMap (map : I → J → ℝ) (v : I → ℝ) (k : J) : ℝ :=
  ∑ i, map i k * v i

def outputGram (map : I → J → ℝ) (v : I → ℝ) : I → ℝ :=
  forwardMap map (transposeMap map v)

theorem finite_transpose_contracts (map : I → J → ℝ) (v : I → ℝ) (x : J → ℝ) :
    dot v (forwardMap map x) = dot (transposeMap map v) x := by
  unfold dot forwardMap transposeMap
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem finite_output_gram_symmetric (map : I → J → ℝ) (v w : I → ℝ) :
    dot v (outputGram map w) = dot (outputGram map v) w := by
  unfold outputGram
  rw [dot_comm (forwardMap map (transposeMap map v)) w, finite_transpose_contracts,
      finite_transpose_contracts, dot_comm]

/-- For a fixed affine shared encoder the exact induced raw update is the
Gram action on the handoff, even under ordinary unpreconditioned SGD. -/
theorem affine_encoder_induced_raw_step (map : I → J → ℝ) (bias v : I → ℝ)
    (param : J → ℝ) (η : ℝ) :
    bias + forwardMap map (rawStep param (transposeMap map v) (-η))
      = rawStep (bias + forwardMap map param) (outputGram map v) (-η) := by
  ext i
  simp only [Pi.add_apply, rawStep, outputGram, forwardMap, mul_add, Finset.sum_add_distrib]
  have swap : (∑ k, map i k * (-η * transposeMap map v k)) =
      (-η) * ∑ k, map i k * transposeMap map v k := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [swap, add_assoc]

def two (a b : ℝ) (i : Fin 2) : ℝ := if i.val = 0 then a else b

def diagonal2 (a b : ℝ) (x : Fin 2 → ℝ) (i : Fin 2) : ℝ := two a b i * x i

/-- A diagonal Jacobian with diagonal (1, 2) yields Gram diagonal (1, 4).
A gradient tangent at (1, 1) maps to a non-tangent output. -/
theorem shared_encoder_gram_counterexample :
    dot (two 1 1) (two 1 (-1)) = 0 ∧
    dot (two 1 1) (diagonal2 1 2 (diagonal2 1 2 (two 1 (-1)))) = -3 := by
  norm_num [dot, two, diagonal2, Fin.sum_univ_two]

def firstAdamDirection (epsilon : ℝ) (w : Fin 2 → ℝ) (i : Fin 2) : ℝ :=
  w i / (|w i| + epsilon)

/-- With zero initialized moments, ordinary bias correction, no decay and
epsilon 1, the first Adam direction already breaks raw tangency. -/
theorem first_adam_direction_counterexample :
    dot (two 2 1) (two 1 (-2)) = 0 ∧
    dot (two 2 1) (firstAdamDirection 1 (two 1 (-2))) = 1/3 := by
  norm_num [dot, two, firstAdamDirection, Fin.sum_univ_two]


/-- The simple first-step failure persists at every strictly positive epsilon. -/
theorem first_adam_direction_radial_for_all_positive_epsilon (epsilon : ℝ) (he : 0 < epsilon) :
    dot (two 2 1) (firstAdamDirection epsilon (two 1 (-2)))
      = 2/((1+epsilon)*(2+epsilon)) ∧
    0 < dot (two 2 1) (firstAdamDirection epsilon (two 1 (-2))) := by
  have h1 : 0 < 1+epsilon := by linarith
  have h2 : 0 < 2+epsilon := by linarith
  have hd : dot (two 2 1) (firstAdamDirection epsilon (two 1 (-2))) =
      2/((1+epsilon)*(2+epsilon)) := by
    norm_num [dot, two, firstAdamDirection, Fin.sum_univ_two]
    field_simp
    ring
  exact ⟨hd, hd ▸ div_pos (by norm_num) (mul_pos h1 h2)⟩

end

end KAM.NormalizationRadialTangent
