import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.Module.LinearMap.End
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Angular separation after a shared linear pullback

The lower expansion is needed only on the span of the two raw directions.
The upper bound is needed only on the two raw unit directions themselves.
These are exact real-norm statements for one fixed linear map.
-/

namespace KAM.PullbackAngle

open scoped InnerProductSpace
noncomputable section

variable {E F : Type*}
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [NormedAddCommGroup F] [InnerProductSpace ℝ F]

def normCos (x y : F) : ℝ := ⟪x,y⟫_ℝ / (‖x‖ * ‖y‖)

def normalized (x : F) : F := ‖x‖⁻¹ • x

theorem norm_normalized (x : F) (hx : x ≠ 0) : ‖normalized x‖ = 1 := by
  have hp : 0 < ‖x‖ := norm_pos_iff.mpr hx
  rw [normalized,norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hp),inv_mul_cancel₀ hp.ne']

theorem normalized_inner (x y : F) (hx : x ≠ 0) (hy : y ≠ 0) :
    ⟪normalized x,normalized y⟫_ℝ = normCos x y := by
  rw [normalized,normalized,real_inner_smul_left,real_inner_smul_right,normCos]
  have nx : ‖x‖ ≠ 0 := (norm_pos_iff.mpr hx).ne'
  have ny : ‖y‖ ≠ 0 := (norm_pos_iff.mpr hy).ne'
  field_simp

theorem normalized_chord (x y : F) (hx : x ≠ 0) (hy : y ≠ 0) :
    ‖normalized x - normalized y‖^2 = 2 - 2 * normCos x y ∧
    ‖normalized x + normalized y‖^2 = 2 + 2 * normCos x y := by
  constructor
  · rw [norm_sub_sq_real,norm_normalized x hx,norm_normalized y hy,normalized_inner x y hx hy]
    ring
  · rw [norm_add_sq_real,norm_normalized x hx,norm_normalized y hy,normalized_inner x y hx hy]
    ring

theorem raw_gram (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1) (a b : ℝ) :
    ‖a • u + b • v‖^2 = a^2 + 2*a*b*⟪u,v⟫_ℝ+b^2 := by
  rw [norm_add_sq_real,norm_smul,norm_smul,real_inner_smul_left,real_inner_smul_right,
    unit_u,unit_v,mul_one,mul_one,Real.norm_eq_abs,Real.norm_eq_abs,sq_abs,sq_abs]
  ring

theorem raw_gram_lower (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (r : ℝ) (hr : |⟪u,v⟫_ℝ| ≤ r) (a b : ℝ) :
    (1-r) * (a^2+b^2) ≤ ‖a • u + b • v‖^2 := by
  have r0 : 0 ≤ r := (abs_nonneg _).trans hr
  have hprod : |a*b*⟪u,v⟫_ℝ| ≤ (|a| * |b|) * r := by
    rw [abs_mul,abs_mul]
    exact mul_le_mul_of_nonneg_left hr (mul_nonneg (abs_nonneg _) (abs_nonneg _))
  have hab : 2 * |a| * |b| ≤ a^2 + b^2 := by
    have h := sq_nonneg (|a|-|b|)
    rw [show (|a|-|b|)^2 = |a|^2 - 2 * |a| * |b| + |b|^2 by ring,sq_abs,sq_abs] at h
    linarith
  have hb := mul_le_mul_of_nonneg_right hab r0
  have hneg := neg_abs_le (a*b*⟪u,v⟫_ℝ)
  rw [raw_gram u v unit_u unit_v]
  nlinarith only [hprod,hneg,hb]

/-- A data-dependent version retains both observed endpoint lengths. -/
theorem reciprocal_angle_floor (J : E →ₗ[ℝ] F) (u v : E)
    (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (m r : ℝ) (hm : 0 < m) (hr : |⟪u,v⟫_ℝ| ≤ r)
    (lower : ∀ a b : ℝ, m * ‖a • u + b • v‖ ≤ ‖J (a • u + b • v)‖) :
    (m^2 * (1-r) / 2) * ((‖J u‖⁻¹)^2 + (‖J v‖⁻¹)^2)
      ≤ 1 - |normCos (J u) (J v)| := by
  have mu : m ≤ ‖J u‖ := by simpa [unit_u] using lower 1 0
  have mv : m ≤ ‖J v‖ := by simpa [unit_v] using lower 0 1
  have hju : J u ≠ 0 := norm_pos_iff.mp (hm.trans_le mu)
  have hjv : J v ≠ 0 := norm_pos_iff.mp (hm.trans_le mv)
  let a : ℝ := ‖J u‖⁻¹
  let b : ℝ := ‖J v‖⁻¹
  have scale_bound (s t : ℝ) :
      m^2 * (1-r) * (s^2+t^2) ≤ ‖J (s • u + t • v)‖^2 := by
    have hh := pow_le_pow_left₀ (mul_nonneg hm.le (norm_nonneg _)) (lower s t) 2
    rw [mul_pow] at hh
    have hl := mul_le_mul_of_nonneg_left (raw_gram_lower u v unit_u unit_v r hr s t) (sq_nonneg m)
    calc
      m^2 * (1-r) * (s^2+t^2) = m^2 * ((1-r) * (s^2+t^2)) := by ring
      _ ≤ m^2 * ‖s • u + t • v‖^2 := hl
      _ ≤ _ := hh
  have hplus := scale_bound a b
  have hminus := scale_bound a (-b)
  rw [map_add,map_smul,map_smul] at hplus hminus
  rw [neg_smul, ← sub_eq_add_neg, neg_sq] at hminus
  change m^2 * (1-r) * (a^2+b^2) ≤ ‖normalized (J u) + normalized (J v)‖^2 at hplus
  change m^2 * (1-r) * (a^2+b^2) ≤ ‖normalized (J u) - normalized (J v)‖^2 at hminus
  obtain ⟨hsub,hadd⟩ := normalized_chord (J u) (J v) hju hjv
  rw [hadd] at hplus
  rw [hsub] at hminus
  change (m^2 * (1-r) / 2) * (a^2+b^2) ≤ 1-|normCos (J u) (J v)|
  rcases le_total 0 (normCos (J u) (J v)) with hc | hc
  · rw [abs_of_nonneg hc]
    nlinarith only [hminus]
  · rw [abs_of_nonpos hc]
    nlinarith only [hplus]

/-- Uniform endpoint upper bounds give a simple quadratic conditioning certificate. -/
theorem angle_floor (J : E →ₗ[ℝ] F) (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (m M r : ℝ) (hm : 0 < m) (hr : |⟪u,v⟫_ℝ| ≤ r) (r1 : r < 1)
    (lower : ∀ a b : ℝ, m * ‖a • u + b • v‖ ≤ ‖J (a • u + b • v)‖)
    (upper_u : ‖J u‖ ≤ M) (upper_v : ‖J v‖ ≤ M) :
    (m/M)^2 * (1-r) ≤ 1 - |normCos (J u) (J v)| := by
  have mu : m ≤ ‖J u‖ := by simpa [unit_u] using lower 1 0
  have mv : m ≤ ‖J v‖ := by simpa [unit_v] using lower 0 1
  have hM : 0 < M := (hm.trans_le mu).trans_le upper_u
  have hu := inv_anti₀ (hm.trans_le mu) upper_u
  have hv := inv_anti₀ (hm.trans_le mv) upper_v
  have hu2 := pow_le_pow_left₀ (inv_nonneg.mpr hM.le) hu 2
  have hv2 := pow_le_pow_left₀ (inv_nonneg.mpr hM.le) hv 2
  have hp : 0 ≤ m^2 * (1-r) / 2 :=
    div_nonneg (mul_nonneg (sq_nonneg m) (sub_nonneg.mpr r1.le)) (by norm_num)
  calc
    (m/M)^2 * (1-r) = (m^2*(1-r)/2) * (M⁻¹^2+M⁻¹^2) := by
      rw [div_eq_mul_inv m M]
      ring
    _ ≤ (m^2*(1-r)/2) * ((‖J u‖⁻¹)^2+(‖J v‖⁻¹)^2) := by
      exact mul_le_mul_of_nonneg_left (add_le_add hu2 hv2) hp
    _ ≤ _ := reciprocal_angle_floor J u v unit_u unit_v m r hm hr lower

theorem strict_image_separation (J : E →ₗ[ℝ] F) (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (m M r : ℝ) (hm : 0 < m) (hr : |⟪u,v⟫_ℝ| ≤ r) (r1 : r < 1)
    (lower : ∀ a b : ℝ, m * ‖a • u + b • v‖ ≤ ‖J (a • u + b • v)‖)
    (upper_u : ‖J u‖ ≤ M) (upper_v : ‖J v‖ ≤ M) :
    |normCos (J u) (J v)| < 1 := by
  have mu : m ≤ ‖J u‖ := by simpa [unit_u] using lower 1 0
  have hM : 0 < M := (hm.trans_le mu).trans_le upper_u
  have hpos : 0 < (m/M)^2 * (1-r) := mul_pos (pow_pos (div_pos hm hM) _) (sub_pos.mpr r1)
  have hl := angle_floor J u v unit_u unit_v m M r hm hr r1 lower upper_u upper_v
  linarith

/-- Absolute unit image cosine occurs exactly when a normalized sum or
difference of the original directions is in the kernel. -/
theorem collinear_iff_null_normalized_combination (J : E →ₗ[ℝ] F) (u v : E)
    (hu : J u ≠ 0) (hv : J v ≠ 0) :
    |normCos (J u) (J v)| = 1 ↔
      J (‖J u‖⁻¹ • u - ‖J v‖⁻¹ • v) = 0 ∨
      J (‖J u‖⁻¹ • u + ‖J v‖⁻¹ • v) = 0 := by
  simp only [map_sub,map_add,map_smul]
  change _ ↔ normalized (J u) - normalized (J v) = 0 ∨ normalized (J u) + normalized (J v) = 0
  obtain ⟨hsub,hadd⟩ := normalized_chord (J u) (J v) hu hv
  constructor
  · intro H
    rcases le_total 0 (normCos (J u) (J v)) with hc | hc
    · left
      rw [abs_of_nonneg hc] at H
      have hn : ‖normalized (J u) - normalized (J v)‖^2 = 0 := by linarith only [hsub,H]
      exact norm_eq_zero.mp (pow_eq_zero hn)
    · right
      rw [abs_of_nonpos hc] at H
      have hn : ‖normalized (J u) + normalized (J v)‖^2 = 0 := by linarith only [hadd,H]
      exact norm_eq_zero.mp (pow_eq_zero hn)
  · rintro (H | H)
    · rw [H,norm_zero] at hsub
      have H1 : normCos (J u) (J v) = 1 := by nlinarith only [hsub]
      rw [H1,abs_one]
    · rw [H,norm_zero] at hadd
      have H1 : normCos (J u) (J v) = -1 := by nlinarith only [hadd]
      rw [H1,abs_neg,abs_one]

def readAlong (a : E) : E →ₗ[ℝ] ℝ where
  toFun x := ⟪a,x⟫_ℝ
  map_add' x y := inner_add_right a x y
  map_smul' r x := real_inner_smul_right a x r

/-- Orthogonal raw directions can collapse to the same nonzero image. -/
theorem rank_one_parallel_witness (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (orthogonal : ⟪u,v⟫_ℝ = 0) :
    normCos u v = 0 ∧
    readAlong (u+v) u = 1 ∧ readAlong (u+v) v = 1 ∧
    normCos (readAlong (u+v) u) (readAlong (u+v) v) = 1 := by
  have rev : ⟪v,u⟫_ℝ = 0 := by rwa [real_inner_comm]
  have u1 : readAlong (u+v) u = 1 := by
    change ⟪u+v,u⟫_ℝ = 1
    rw [inner_add_left,real_inner_self_eq_norm_sq,unit_u,rev]
    norm_num
  have v1 : readAlong (u+v) v = 1 := by
    change ⟪u+v,v⟫_ℝ = 1
    rw [inner_add_left,real_inner_self_eq_norm_sq,unit_v,orthogonal]
    norm_num
  exact ⟨by simp [normCos,orthogonal],u1,v1, by simp [u1,v1,normCos]⟩

/-- The same obstruction permits strictly opposite images. -/
theorem rank_one_antiparallel_witness (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (orthogonal : ⟪u,v⟫_ℝ = 0) :
    normCos u v = 0 ∧
    readAlong (u-v) u = 1 ∧ readAlong (u-v) v = -1 ∧
    normCos (readAlong (u-v) u) (readAlong (u-v) v) = -1 := by
  have rev : ⟪v,u⟫_ℝ = 0 := by rwa [real_inner_comm]
  have u1 : readAlong (u-v) u = 1 := by
    change ⟪u-v,u⟫_ℝ = 1
    rw [inner_sub_left,real_inner_self_eq_norm_sq,unit_u,rev]
    norm_num
  have v1 : readAlong (u-v) v = -1 := by
    change ⟪u-v,v⟫_ℝ = -1
    rw [inner_sub_left,real_inner_self_eq_norm_sq,unit_v,orthogonal]
    norm_num
  exact ⟨by simp [normCos,orthogonal],u1,v1, by simp [u1,v1,normCos]⟩


def shear (u v : E) (sign scale : ℝ) : E →ₗ[ℝ] E :=
  (readAlong u).smulRight u + (readAlong v).smulRight (sign • u + scale • v)

theorem shear_on_unit_pair (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (orthogonal : ⟪u,v⟫_ℝ = 0) (sign scale : ℝ) :
    shear u v sign scale u = u ∧ shear u v sign scale v = sign • u + scale • v := by
  have rev : ⟪v,u⟫_ℝ = 0 := by rwa [real_inner_comm]
  have first : ⟪u,u⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, unit_u, one_pow]
  have second : ⟪v,v⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, unit_v, one_pow]
  constructor
  · change ⟪u,u⟫_ℝ • u + ⟪v,u⟫_ℝ • (sign • u + scale • v) = u
    simp [first,rev]
  · change ⟪u,v⟫_ℝ • u + ⟪v,v⟫_ℝ • (sign • u + scale • v) = sign • u + scale • v
    simp [second,orthogonal]

theorem shear_angle_formula (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (orthogonal : ⟪u,v⟫_ℝ = 0) (sign scale : ℝ) :
    normCos (shear u v sign scale u) (shear u v sign scale v) =
      sign / Real.sqrt (sign^2+scale^2) := by
  obtain ⟨hu,hv⟩ := shear_on_unit_pair u v unit_u unit_v orthogonal sign scale
  have hsq : ‖sign • u + scale • v‖^2 = sign^2 + scale^2 := by
    rw [raw_gram u v unit_u unit_v sign scale,orthogonal,mul_zero,add_zero]
  have hn : ‖sign • u + scale • v‖ = Real.sqrt (sign^2 + scale^2) := by
    rw [← hsq,Real.sqrt_sq (norm_nonneg _)]
  rw [hu,hv,normCos,unit_u,one_mul,hn,inner_add_right,real_inner_smul_right,
    real_inner_smul_right,real_inner_self_eq_norm_sq,unit_u,orthogonal,mul_zero,add_zero,one_pow,mul_one]

/-- When the second coordinate is nonzero, the shear has no kernel on
the span of the two raw directions. -/
theorem shear_injective_on_pair_span (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (orthogonal : ⟪u,v⟫_ℝ = 0) (sign scale : ℝ) (hn : scale ≠ 0)
    (a b : ℝ) (h : shear u v sign scale (a • u + b • v) = 0) : a = 0 ∧ b = 0 := by
  obtain ⟨hu,hv⟩ := shear_on_unit_pair u v unit_u unit_v orthogonal sign scale
  have rev : ⟪v,u⟫_ℝ = 0 := by rwa [real_inner_comm]
  rw [map_add,map_smul,map_smul,hu,hv] at h
  have hvread : ⟪v,a • u + b • (sign • u + scale • v)⟫_ℝ = 0 := by
    rw [h,inner_zero_right]
  simp only [inner_add_right,real_inner_smul_right,rev,real_inner_self_eq_norm_sq,
    unit_v,one_pow,mul_zero,mul_one,zero_add] at hvread
  have hb0 : b = 0 := (mul_eq_zero.mp hvread).resolve_right hn
  rw [hb0,zero_smul,add_zero] at h
  have ha := congrArg (readAlong u) h
  change ⟪u,a • u⟫_ℝ = ⟪u,0⟫_ℝ at ha
  simp only [inner_zero_right,real_inner_smul_right,real_inner_self_eq_norm_sq,unit_u,one_pow,mul_one] at ha
  exact ⟨ha,hb0⟩

/-- A nonzero but ill-conditioned shear can make either image sign nearly
collinear, even with orthogonal raw unit directions. -/
theorem shear_near_collinearity (u v : E) (unit_u : ‖u‖ = 1) (unit_v : ‖v‖ = 1)
    (orthogonal : ⟪u,v⟫_ℝ = 0) (sign scale : ℝ) (unit_sign : |sign| = 1) :
    1 - |normCos (shear u v sign scale u) (shear u v sign scale v)| ≤ scale^2 / 2 := by
  have hsign : sign^2 = 1 := by rw [← sq_abs,unit_sign,one_pow]
  rw [shear_angle_formula u v unit_u unit_v orthogonal,hsign,abs_div,unit_sign,
    abs_of_nonneg (Real.sqrt_nonneg _)]
  let x := Real.sqrt (1+scale^2)
  change 1-1/x ≤ scale^2/2
  have hx1 : 1 ≤ x := Real.one_le_sqrt.mpr (by nlinarith only [sq_nonneg scale])
  have hx0 : 0 < x := zero_lt_one.trans_le hx1
  have hxsq : x^2 = 1+scale^2 := Real.sq_sqrt (by positivity)
  calc
    1-1/x = (x-1)/x := by field_simp
    _ ≤ x-1 := (div_le_iff₀ hx0).mpr (by nlinarith only [sq_nonneg (x-1),hx1])
    _ ≤ scale^2/2 := by nlinarith only [hxsq,sq_nonneg (x-1)]

end

end KAM.PullbackAngle
