import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped RealInnerProductSpace

namespace KAM.OptimizerCap

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A global supporting gradient localizes any feasible point no worse than the current fit. -/
theorem improved_point_halfspace (f : E → ℝ) (u x g : E)
    (support : f u + ⟪g, x - u⟫ ≤ f x) (noWorse : f x ≤ f u) :
    ⟪g, x - u⟫ ≤ 0 := by linarith

/-- The halfspace survives a certified norm error in the stored gradient. -/
theorem approximate_gradient_halfspace (u x g ĝ : E) (r η : ℝ)
    (hu : ‖u‖ ≤ r) (hx : ‖x‖ ≤ r) (hη : 0 ≤ η) (herr : ‖ĝ - g‖ ≤ η)
    (hcut : ⟪g, x - u⟫ ≤ 0) : ⟪ĝ, x - u⟫ ≤ 2 * r * η := by
  have hd : ‖x - u‖ ≤ 2 * r := by
    calc
      ‖x - u‖ ≤ ‖x‖ + ‖u‖ := norm_sub_le _ _
      _ ≤ 2 * r := by linarith
  have hb : ⟪ĝ - g, x - u⟫ ≤ η * (2 * r) :=
    (real_inner_le_norm _ _).trans (mul_le_mul herr hd (norm_nonneg _) hη)
  rw [inner_sub_left] at hb
  linarith

/-- A stored gradient yields an oriented unit normal and certified cap threshold. -/
theorem normalized_gradient_cap (u x ĝ : E) (r η : ℝ)
    (hnz : ĝ ≠ 0) (hcut : ⟪ĝ, x - u⟫ ≤ 2 * r * η) :
    let n := (-‖ĝ‖⁻¹) • ĝ
    ‖n‖ = 1 ∧ ⟪n, u⟫ - (2 * r * η) / ‖ĝ‖ ≤ ⟪n, x⟫ := by
  dsimp
  have hp := norm_pos_iff.mpr hnz
  constructor
  · rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_inv, abs_of_pos hp]
    exact inv_mul_cancel₀ hp.ne'
  · rw [real_inner_smul_left, real_inner_smul_left, inner_sub_right] at *
    simp only [neg_mul, inv_mul_eq_div] at *
    rw [← neg_div, ← neg_div, ← sub_div]
    apply (div_le_div_iff_of_pos_right hp).mpr
    linarith

/-- A cap cut by a nonnegative plane sits in the ball centered on that plane. -/
theorem cap_radius_sq (n x : E) (r t : ℝ)
    (hn : ‖n‖ = 1) (ht : 0 ≤ t) (hx : ‖x‖ ≤ r) (hnx : t ≤ ⟪n, x⟫) :
    ‖x - t • n‖ ^ 2 ≤ r ^ 2 - t ^ 2 := by
  have hxsq : ‖x‖ ^ 2 ≤ r ^ 2 := by
    have hn0 : 0 ≤ ‖x‖ := norm_nonneg _
    nlinarith
  have hcross : t * t ≤ t * ⟪n, x⟫ := mul_le_mul_of_nonneg_left hnx ht
  rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm n x, norm_smul, hn, mul_one,
    Real.norm_eq_abs, abs_of_nonneg ht]
  linarith

/-- Any strict margin wider than the cap's observable score radius has certified sign. -/
theorem cap_score_error (n x a : E) (r t : ℝ)
    (hn : ‖n‖ = 1) (ht : 0 ≤ t) (hx : ‖x‖ ≤ r) (hnx : t ≤ ⟪n, x⟫) :
    |⟪a, x⟫ - t * ⟪a, n⟫| ≤ ‖a‖ * Real.sqrt (r ^ 2 - t ^ 2) := by
  have hs := cap_radius_sq n x r t hn ht hx hnx
  have hnonneg : 0 ≤ r ^ 2 - t ^ 2 := (sq_nonneg _).trans hs
  have hb := (Real.le_sqrt (norm_nonneg _) hnonneg).mpr hs
  calc
    |⟪a, x⟫ - t * ⟪a, n⟫| = |⟪a, x - t • n⟫| := by
      rw [inner_sub_right, real_inner_smul_right]
    _ ≤ ‖a‖ * ‖x - t • n‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖a‖ * Real.sqrt (r ^ 2 - t ^ 2) := mul_le_mul_of_nonneg_left hb (norm_nonneg _)

/-- A one-sided score bound is available for every nonnegative cap multiplier. -/
theorem cap_dual_upper (n x a : E) (r t μ : ℝ)
    (hx : ‖x‖ ≤ r) (hc : t ≤ ⟪n, x⟫) (hμ : 0 ≤ μ) :
    ⟪a, x⟫ ≤ r * ‖a + μ • n‖ - μ * t := by
  have hcross := mul_le_mul_of_nonneg_left hc hμ
  have hn := (real_inner_le_norm (a + μ • n) x).trans
    (mul_le_mul_of_nonneg_left hx (norm_nonneg (a + μ • n)))
  rw [inner_add_left, real_inner_smul_left] at hn
  linarith

/-- The dual bound gives an interval after applying it in both directions. -/
theorem cap_dual_interval (n x a : E) (r t μL μU : ℝ)
    (hx : ‖x‖ ≤ r) (hc : t ≤ ⟪n, x⟫) (hL : 0 ≤ μL) (hU : 0 ≤ μU) :
    μL * t - r * ‖-a + μL • n‖ ≤ ⟪a, x⟫ ∧
      ⟪a, x⟫ ≤ r * ‖a + μU • n‖ - μU * t := by
  have hl := cap_dual_upper n x (-a) r t μL hx hc hL
  rw [inner_neg_left] at hl
  exact ⟨by linarith, cap_dual_upper n x a r t μU hx hc hU⟩

/-- Tightness of a proposed bound can be checked with one endpoint certificate. -/
theorem cap_upper_attained (n w a : E) (r t μ : ℝ)
    (hi : ⟪a + μ • n, w⟫ = r * ‖a + μ • n‖) (hc : μ * (⟪n, w⟫ - t) = 0) :
    ⟪a, w⟫ = r * ‖a + μ • n‖ - μ * t := by
  rw [inner_add_left, real_inner_smul_left] at hi
  linarith [show μ * ⟪n, w⟫ - μ * t = 0 by rw [← mul_sub, hc]]

/-- Pointwise certified strict signs imply a complete strict target-versus-rival ordering. -/
theorem certified_all_rivals {ι : Type*} (n x : E) (r t : ℝ)
    (margin : ι → ℝ) (direction : ι → E) (μL : ι → ℝ)
    (hx : ‖x‖ ≤ r) (hc : t ≤ ⟪n, x⟫) (hl : ∀ i, 0 ≤ μL i)
    (hgap : ∀ i, 0 < margin i + μL i * t - r * ‖-(direction i) + μL i • n‖) :
    ∀ i, 0 < margin i + ⟪direction i, x⟫ := by
  intro i
  have hb := (cap_dual_interval n x (direction i) r t (μL i) 0 hx hc (hl i) le_rfl).1
  linarith [hgap i]


/-- The ball support point is feasible exactly when it also respects the cut. -/
theorem ball_upper_exact (n a : E) (r t : ℝ)
    (hr : 0 ≤ r) (ha : a ≠ 0)
    (hc : t ≤ (r / ‖a‖) * ⟪n, a⟫) :
    ∃ w : E, ‖w‖ ≤ r ∧ t ≤ ⟪n, w⟫ ∧ ⟪a, w⟫ = r * ‖a‖ := by
  have hapos := norm_pos_iff.mpr ha
  have hp : 0 ≤ r / ‖a‖ := div_nonneg hr hapos.le
  refine ⟨(r / ‖a‖) • a, ?_, ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hp, div_mul_cancel₀ _ hapos.ne']
  · rw [real_inner_smul_right]
    exact hc
  · rw [real_inner_smul_right, real_inner_self_eq_norm_sq, pow_two, ← mul_assoc,
      div_mul_cancel₀ _ hapos.ne']

/-- A point on the edge of the cap has the exact longitudinal and transverse coordinates. -/
theorem cap_edge_witness (n e : E) (r t ρ : ℝ)
    (hn : ‖n‖ = 1) (he : ‖e‖ = 1) (horth : ⟪n, e⟫ = 0)
    (hr : 0 ≤ r) (ht : 0 ≤ t) (hρ : 0 ≤ ρ) (hsq : t ^ 2 + ρ ^ 2 = r ^ 2) :
    let w := t • n + ρ • e
    ‖w‖ = r ∧ ⟪n, w⟫ = t ∧ ⟪e, w⟫ = ρ := by
  dsimp
  have hrorth : ⟪e, n⟫ = 0 := by rw [real_inner_comm n e, horth]
  have hnn : ⟪n, n⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hn, one_pow]
  have hee : ⟪e, e⟫ = 1 := by rw [real_inner_self_eq_norm_sq, he, one_pow]
  refine ⟨?_, ?_, ?_⟩
  · have h : ‖t • n + ρ • e‖ ^ 2 = r ^ 2 := by
      rw [norm_add_sq_real, norm_smul, norm_smul, real_inner_smul_left,
        real_inner_smul_right, hn, he, horth]
      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg ht, abs_of_nonneg hρ]
      simpa using hsq
    nlinarith [norm_nonneg (t • n + ρ • e)]
  · rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, hnn, horth]
    ring
  · rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, hrorth, hee]
    ring

/-- When the cut is active, the support value is achieved at the cap edge. -/
theorem cap_edge_upper_exact (n e : E) (r t ρ A B : ℝ)
    (hn : ‖n‖ = 1) (he : ‖e‖ = 1) (horth : ⟪n, e⟫ = 0)
    (hr : 0 ≤ r) (ht : 0 ≤ t) (hρ : 0 < ρ) (hB : 0 ≤ B)
    (hsq : t ^ 2 + ρ ^ 2 = r ^ 2) (hμ : 0 ≤ (B / ρ) * t - A) :
    let a := A • n + B • e
    (∀ x : E, ‖x‖ ≤ r → t ≤ ⟪n, x⟫ → ⟪a, x⟫ ≤ A * t + B * ρ) ∧
      ∃ w : E, ‖w‖ = r ∧ ⟪n, w⟫ = t ∧ ⟪a, w⟫ = A * t + B * ρ := by
  dsimp
  let w := t • n + ρ • e
  let μ := (B / ρ) * t - A
  let a := A • n + B • e
  obtain ⟨hw, hnw, hew⟩ := cap_edge_witness n e r t ρ hn he horth hr ht hρ.le hsq
  change ‖w‖ = r at hw
  change ⟪n, w⟫ = t at hnw
  change ⟪e, w⟫ = ρ at hew
  have hμ0 : 0 ≤ μ := hμ
  have hα : 0 ≤ B / ρ := div_nonneg hB hρ.le
  have halign : a + μ • n = (B / ρ) • w := by
    dsimp [a, w, μ]
    rw [smul_add, smul_smul, smul_smul, div_mul_cancel₀ _ hρ.ne']
    calc
      A • n + B • e + (B / ρ * t - A) • n =
          ((B / ρ * t - A) • n + A • n) + B • e := by ac_rfl
      _ = (B / ρ * t) • n + B • e := by rw [← add_smul, sub_add_cancel]
  have hatt : ⟪a + μ • n, w⟫ = r * ‖a + μ • n‖ := by
    rw [halign, real_inner_smul_left, real_inner_self_eq_norm_sq, norm_smul,
        Real.norm_eq_abs, abs_of_nonneg hα, hw]
    ring
  have hsupp : ⟪a, w⟫ = r * ‖a + μ • n‖ - μ * t :=
    cap_upper_attained n w a r t μ hatt (by rw [hnw, sub_self, mul_zero])
  have hval : ⟪a, w⟫ = A * t + B * ρ := by
    dsimp [a]
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left, hnw, hew]
  constructor
  · intro x hx hc
    exact (cap_dual_upper n x a r t μ hx hc hμ0).trans (by rw [← hsupp, hval])
  · exact ⟨w, hw, hnw, hval⟩


noncomputable def tangentQuadratic (g u : E) (c : ℝ) (v : E) : ℝ :=
  ⟪g, v - u⟫ + (⟪g, v - u⟫ ^ 2) / (2 * c)

/-- The excess over the tangent is exactly a nonnegative quadratic. -/
theorem tangent_quadratic_gap (g u v : E) (c : ℝ) (hc : 0 < c) :
    tangentQuadratic g u c u = 0 ∧
    0 ≤ tangentQuadratic g u c v - ⟪g, v - u⟫ ∧
    tangentQuadratic g u c v - ⟪g, v - u⟫ ≤
      (‖g‖ ^ 2 / (2 * c)) * ‖v - u‖ ^ 2 := by
  constructor
  · simp [tangentQuadratic]
  · have hd : 0 < 2 * c := by linarith
    have hs : ⟪g, v - u⟫ ^ 2 ≤ ‖g‖ ^ 2 * ‖v - u‖ ^ 2 := by
      have hh := abs_real_inner_le_norm g (v-u)
      rw [← sq_abs ⟪g, v - u⟫, ← mul_pow]
      nlinarith [abs_nonneg ⟪g, v - u⟫]
    have hdiv := div_le_div_of_nonneg_right hs hd.le
    constructor
    · simpa [tangentQuadratic] using div_nonneg (sq_nonneg ⟪g, v - u⟫) hd.le
    · unfold tangentQuadratic
      rw [add_sub_cancel_left]
      convert hdiv using 1
      ring

/-- Every strict-cap point can minimize a smooth quadratic with this same tangent. -/
theorem strict_cap_point_realized (g u x : E) (hc : ⟪g, x - u⟫ < 0) :
    let c := -⟪g, x - u⟫
    (∀ v : E, tangentQuadratic g u c x ≤ tangentQuadratic g u c v) ∧
      ∀ v : E, tangentQuadratic g u c v - tangentQuadratic g u c x =
        (⟪g, v - u⟫ + c) ^ 2 / (2 * c) := by
  dsimp
  let c := -⟪g, x - u⟫
  have hcp : 0 < c := neg_pos.mpr hc
  have h2c : 2 * c ≠ 0 := by positivity
  have hfactor (v : E) :
      tangentQuadratic g u c v - tangentQuadratic g u c x =
        (⟪g, v - u⟫ + c) ^ 2 / (2 * c) := by
    unfold tangentQuadratic
    have hx : ⟪g, x - u⟫ = -c := by simp [c]
    conv_lhs => rw [hx]
    field_simp [h2c]
    ring
  constructor
  · intro v
    have hp : 0 ≤ (⟪g, v - u⟫ + c) ^ 2 / (2 * c) := by positivity
    have hh := hfactor v
    change tangentQuadratic g u c x ≤ tangentQuadratic g u c v
    linarith
  · exact hfactor


/-- The explicit objective is convex on every segment, by an exact weighted variance identity. -/
theorem tangent_quadratic_convex_combination (g u v w : E) (c s : ℝ)
    (hc : 0 < c) (hs : 0 ≤ s) (hs1 : s ≤ 1) :
    let z := (1 - s) • v + s • w
    (1 - s) * tangentQuadratic g u c v + s * tangentQuadratic g u c w -
      tangentQuadratic g u c z =
      s * (1-s) * (⟪g, v - u⟫ - ⟪g, w - u⟫) ^ 2 / (2 * c) ∧
    tangentQuadratic g u c z ≤
      (1 - s) * tangentQuadratic g u c v + s * tangentQuadratic g u c w := by
  dsimp
  have h2c : 2 * c ≠ 0 := by positivity
  have hfactor :
      (1 - s) * tangentQuadratic g u c v + s * tangentQuadratic g u c w -
        tangentQuadratic g u c ((1 - s) • v + s • w) =
        s * (1-s) * (⟪g, v - u⟫ - ⟪g, w - u⟫) ^ 2 / (2 * c) := by
    unfold tangentQuadratic
    simp only [inner_sub_right, inner_add_right, real_inner_smul_right]
    field_simp [h2c]
    ring
  refine ⟨hfactor, ?_⟩
  have h : 0 ≤ s * (1-s) * (⟪g, v - u⟫ - ⟪g, w - u⟫) ^ 2 / (2 * c) := by
    have hleft : 0 ≤ 1 - s := by linarith
    positivity
  linarith


/-- The displacement itself gives a tighter gradient-error bound before using the ball. -/
theorem approximate_gradient_displacement_cut (u x g ĝ : E) (η : ℝ)
    (herr : ‖ĝ - g‖ ≤ η) (hcut : ⟪g, x - u⟫ ≤ 0) :
    ⟪ĝ, x - u⟫ ≤ η * ‖x - u‖ := by
  have h := (real_inner_le_norm (ĝ - g) (x - u)).trans
    (mul_le_mul_of_nonneg_right herr (norm_nonneg _))
  rw [inner_sub_left] at h
  linarith

/-- The negative parallel direction has a sharp witness even in dimension one. -/
theorem cap_negative_parallel_exact (n : E) (r t A : ℝ)
    (hn : ‖n‖ = 1) (ht : 0 ≤ t) (hr : t ≤ r) (hA : A ≤ 0) :
    (∀ x : E, t ≤ ⟪n, x⟫ → ⟪A • n, x⟫ ≤ A * t) ∧
      (‖t • n‖ ≤ r ∧ ⟪n, t • n⟫ = t ∧ ⟪A • n, t • n⟫ = A * t) := by
  have hnn : ⟪n, n⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hn, one_pow]
  constructor
  · intro x hx
    rw [real_inner_smul_left]
    exact mul_le_mul_of_nonpos_left hx hA
  · refine ⟨?_, ?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht, hn, mul_one]
      exact hr
    · rw [real_inner_smul_right, hnn, mul_one]
    · rw [real_inner_smul_left, real_inner_smul_right, hnn, mul_one]

/-- Mixing with a feasible strict-side point moves any boundary point into the strict side. -/
theorem strict_cap_mix (u x z g : E) (r s : ℝ)
    (hx : ‖x‖ ≤ r) (hz : ‖z‖ ≤ r) (hcut : ⟪g, x - u⟫ ≤ 0) (hstrict : ⟪g, z - u⟫ < 0)
    (hs0 : 0 < s) (hs1 : s ≤ 1) :
    let y := (1 - s) • x + s • z
    ‖y‖ ≤ r ∧ ⟪g, y - u⟫ < 0 := by
  dsimp
  have hc : 0 ≤ 1 - s := by linarith
  constructor
  · refine (norm_add_le _ _).trans ?_
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg hc, abs_of_nonneg hs0.le]
    calc
      (1 - s) * ‖x‖ + s * ‖z‖ ≤ (1 - s) * r + s * r :=
        add_le_add (mul_le_mul_of_nonneg_left hx hc) (mul_le_mul_of_nonneg_left hz hs0.le)
      _ = r := by ring
  · have hrewrite :
      ⟪g, (1 - s) • x + s • z - u⟫ = (1 - s) * ⟪g, x - u⟫ + s * ⟪g, z - u⟫ := by
      simp only [inner_sub_right, inner_add_right, real_inner_smul_right]
      ring
    rw [hrewrite]
    have ha : (1-s) * ⟪g, x-u⟫ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hc hcut
    have hb : s * ⟪g, z-u⟫ < 0 := mul_neg_of_pos_of_neg hs0 hstrict
    linarith

end KAM.OptimizerCap
