import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

/-! Exact fixed-state geometry of two normalized factor gradients. -/

noncomputable section

open scoped InnerProductSpace

namespace KAM.NormMatchedFactorDescent

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def energy (rho x y : ℝ) : ℝ := x ^ 2 + 2 * rho * x * y + y ^ 2

def jointForm (rho p q : ℝ) : ℝ := p ^ 2 - 2 * rho * p * q + q ^ 2

theorem positive_rescale_sign (p s : ℝ) (hs : 0 < s) :
    0 < s * p ↔ 0 < p := mul_pos_iff_of_pos_left hs

theorem normalized_weighted_alignments (u v : E) (x y : ℝ)
    (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    ⟪u, x • u + y • v⟫_ℝ = x + ⟪u, v⟫_ℝ * y ∧
    ⟪v, x • u + y • v⟫_ℝ = ⟪u, v⟫_ℝ * x + y := by
  constructor
  · rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, hu]
    ring
  · rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, hv, real_inner_comm u v]
    ring

theorem normalized_weighted_energy (u v : E) (x y : ℝ) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    ‖x • u + y • v‖ ^ 2 = energy ⟪u, v⟫_ℝ x y := by
  rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, hu, hv,
    mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right]
  unfold energy
  ring

theorem opposed_mixture_joint_iff (c x y s : ℝ) (hc : 0 < c) (hy : 0 < y) (hs : 0 < s) :
    (0 < s * (x - c * y) ∧ 0 < s * (y - c * x)) ↔
      c < x / y ∧ x / y < 1 / c := by
  rw [positive_rescale_sign _ _ hs, positive_rescale_sign _ _ hs,
    lt_div_iff₀ hy, div_lt_div_iff₀ hy hc]
  constructor <;> intro h <;> constructor <;> linarith [h.1, h.2]

theorem ellipse_span_identity (rho x y : ℝ) :
    jointForm rho (x + rho * y) (rho * x + y) =
      (1 - rho ^ 2) * energy rho x y := by
  unfold jointForm energy
  ring

theorem joint_alignment_ellipse (u v d : E) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1)
    (detPos : 0 < 1 - ⟪u, v⟫_ℝ ^ 2) :
    jointForm ⟪u, v⟫_ℝ ⟪u, d⟫_ℝ ⟪v, d⟫_ℝ ≤ (1 - ⟪u, v⟫_ℝ ^ 2) * ‖d‖ ^ 2 := by
  let rho := ⟪u, v⟫_ℝ
  let p := ⟪u, d⟫_ℝ
  let q := ⟪v, d⟫_ℝ
  let det := 1 - rho ^ 2
  let z : E := (p - rho * q) • u + (q - rho * p) • v
  have hz : ‖z‖ ^ 2 = det * jointForm rho p q := by
    rw [normalized_weighted_energy u v _ _ hu hv]
    change energy rho _ _ = _
    dsimp [det]
    unfold energy jointForm
    ring
  have hiz : ⟪d, z⟫_ℝ = jointForm rho p q := by
    change ⟪d, (p - rho * q) • u + (q - rho * p) • v⟫_ℝ = _
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_comm u d, real_inner_comm v d]
    change (p - rho * q) * p + (q - rho * p) * q = _
    unfold jointForm
    ring
  have hrem : ‖det • d - z‖ ^ 2 = det * (det * ‖d‖ ^ 2 - jointForm rho p q) := by
    rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
      real_inner_smul_left, hiz, hz]
    ring
  have hnon : 0 ≤ det * (det * ‖d‖ ^ 2 - jointForm rho p q) := hrem ▸ sq_nonneg _
  change jointForm rho p q ≤ det * ‖d‖ ^ 2
  exact sub_nonneg.mp (nonneg_of_mul_nonneg_right hnon detPos)

theorem fixed_radius_maximin_upper (u v d : E) (R : ℝ) (hr : ‖d‖ ≤ R) :
    min ⟪u, d⟫_ℝ ⟪v, d⟫_ℝ ≤ R * ‖u + v‖ / 2 := by
  have hl := min_le_left ⟪u, d⟫_ℝ ⟪v, d⟫_ℝ
  have hh := min_le_right ⟪u, d⟫_ℝ ⟪v, d⟫_ℝ
  have hi := (real_inner_le_norm (u+v) d).trans (mul_le_mul_of_nonneg_left hr (norm_nonneg _))
  rw [inner_add_left] at hi
  nlinarith only [hl, hh, hi]

theorem unit_bisector_size (u v : E) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    ‖u + v‖ / 2 = Real.sqrt ((1 + ⟪u, v⟫_ℝ) / 2) := by
  have h := norm_add_sq_real u v
  rw [hu, hv] at h
  have hn : 0 ≤ ‖u + v‖ / 2 := by positivity
  have hm : (‖u + v‖ / 2) ^ 2 = (1 + ⟪u, v⟫_ℝ) / 2 := by nlinarith only [h]
  have non : 0 ≤ (1 + ⟪u, v⟫_ℝ) / 2 := by rw [← hm]; positivity
  have hm2 : (‖u + v‖ / 2)^2 = Real.sqrt ((1 + ⟪u, v⟫_ℝ) / 2)^2 :=
    hm.trans (Real.sq_sqrt non).symm
  obtain h' | h' := (sq_eq_sq_iff_eq_or_eq_neg.mp hm2)
  · exact h'
  · linarith [Real.sqrt_nonneg ((1 + ⟪u, v⟫_ℝ) / 2)]

theorem fixed_radius_maximin_attained (u v : E) (R : ℝ) (hR : 0 ≤ R)
    (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (hcos : -1 < ⟪u, v⟫_ℝ) :
    ∃ d : E, ‖d‖ = R ∧
      ⟪u, d⟫_ℝ = R * (‖u + v‖ / 2) ∧ ⟪v, d⟫_ℝ = R * (‖u + v‖ / 2) := by
  have t := norm_add_sq_real u v
  rw [hu, hv] at t
  have nz : 0 < ‖u + v‖ := by
    by_contra! wrong
    have x : ‖u+v‖ = 0 := le_antisymm wrong (norm_nonneg _)
    rw [x] at t
    nlinarith only [t,hcos]
  refine ⟨(R / ‖u+v‖) • (u+v), ?_, ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hR nz.le)]
    field_simp
  · rw [real_inner_smul_right, inner_add_right, real_inner_self_eq_norm_sq, hu]
    field_simp [ne_of_gt nz]
    nlinarith only [t, congrArg (fun q : ℝ => R*q) t]
  · rw [real_inner_smul_right, inner_add_right, real_inner_self_eq_norm_sq, hv,
      real_inner_comm u v]
    field_simp [ne_of_gt nz]
    nlinarith only [t, congrArg (fun q : ℝ => R*q) t]

theorem antibisector_cannot_decrease_both (u v d : E)
    (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (hcos : ⟪u, v⟫_ℝ = -1) :
    ¬ (0 < ⟪u, d⟫_ℝ ∧ 0 < ⟪v, d⟫_ℝ) := by
  have h := norm_add_sq_real u v
  rw [hu, hv, hcos] at h
  have hz : ‖u + v‖ = 0 := by
    have q : ‖u+v‖ ^ 2 = 0 := by nlinarith only [h]
    exact pow_eq_zero q
  have a := fixed_radius_maximin_upper u v d ‖d‖ le_rfl
  rw [hz, mul_zero, zero_div] at a
  intro p
  exact (not_lt_of_ge a) (lt_min p.1 p.2)

theorem inverse_root_weights_equalize_unclipped (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    a * Real.sqrt (b/a) = b * Real.sqrt (a/b) := by
  have h1 : (a * Real.sqrt (b/a))^2 = a*b := by
    rw [mul_pow, Real.sq_sqrt (div_nonneg hb.le ha.le)]
    field_simp
  have h2 : (b * Real.sqrt (a/b))^2 = a*b := by
    rw [mul_pow, Real.sq_sqrt (div_nonneg ha.le hb.le)]
    field_simp
  obtain same | neg := sq_eq_sq_iff_eq_or_eq_neg.mp (h1.trans h2.symm)
  · exact same
  · linarith [mul_nonneg ha.le (Real.sqrt_nonneg (b/a)), mul_nonneg hb.le (Real.sqrt_nonneg (a/b))]

theorem negative_step_first_order_iff (g d : E) (rate : ℝ) (hr : 0 < rate) :
    ⟪g, (-rate) • d⟫_ℝ < 0 ↔ 0 < ⟪g, d⟫_ℝ := by
  rw [real_inner_smul_right, neg_mul, neg_lt_zero]
  exact positive_rescale_sign _ _ hr

theorem scalar_plus_aux_maximin_upper (u v scalar d : E) (R strength : ℝ)
    (hr : ‖d‖ ≤ R) (hs : 0 ≤ strength) :
    min ⟪u, scalar + strength • d⟫_ℝ ⟪v, scalar + strength • d⟫_ℝ ≤
      (⟪u, scalar⟫_ℝ + ⟪v, scalar⟫_ℝ) / 2 + strength * R * ‖u + v‖ / 2 := by
  let a := ⟪u, scalar + strength • d⟫_ℝ
  let b := ⟪v, scalar + strength • d⟫_ℝ
  have ha := min_le_left a b
  have hb := min_le_right a b
  have hsums : a+b = ⟪u, scalar⟫_ℝ + ⟪v, scalar⟫_ℝ +
      strength * ⟪u+v, d⟫_ℝ := by
    dsimp [a,b]
    rw [inner_add_right, inner_add_right, real_inner_smul_right, real_inner_smul_right,
      inner_add_left]
    ring
  have hmax := (real_inner_le_norm (u+v) d).trans (mul_le_mul_of_nonneg_left hr (norm_nonneg _))
  have bound := mul_le_mul_of_nonneg_left hmax hs
  change min a b ≤ _
  nlinarith only [ha,hb,hsums,bound]

theorem composite_opposition (u d : E) (weight : ℝ) (hw : weight < 1)
    (hd : 0 < ⟪u, d⟫_ℝ) :
    ⟪u, -d + weight • d⟫_ℝ < 0 := by
  rw [inner_add_right, inner_neg_right, real_inner_smul_right]
  nlinarith only [mul_pos (sub_pos.mpr hw) hd]

theorem clipped_norm_matched_witness :
    ∃ scaleBalanced scaleReversed : ℝ,
      1/4 ≤ scaleBalanced ∧ scaleBalanced ≤ 4 ∧
      1/4 ≤ scaleReversed ∧ scaleReversed ≤ 4 ∧
      energy (-3/5) (4*scaleBalanced) (2*scaleBalanced) = energy (-3/5) 8 1 ∧
      energy (-3/5) (16*scaleReversed) (scaleReversed/2) = energy (-3/5) 8 1 ∧
      0 < scaleBalanced * (4 - (3/5)*2) ∧ scaleBalanced * (2 - (3/5)*4) < 0 := by
  let b := Real.sqrt (277/52)
  let r := Real.sqrt (1108/4933)
  have hb : b ^ 2 = 277/52 := Real.sq_sqrt (by norm_num)
  have hr : r ^ 2 = 1108/4933 := Real.sq_sqrt (by norm_num)
  refine ⟨b, r, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact (Real.le_sqrt (by norm_num) (by norm_num)).mpr (by norm_num)
  · exact (Real.sqrt_le_left (by norm_num)).mpr (by norm_num)
  · exact (Real.le_sqrt (by norm_num) (by norm_num)).mpr (by norm_num)
  · exact (Real.sqrt_le_left (by norm_num)).mpr (by norm_num)
  · unfold energy
    nlinarith only [hb]
  · unfold energy
    nlinarith only [hr]
  · exact mul_pos (Real.sqrt_pos.2 (by norm_num)) (by norm_num)
  · exact mul_neg_of_pos_of_neg (Real.sqrt_pos.2 (by norm_num)) (by norm_num)

end KAM.NormMatchedFactorDescent
