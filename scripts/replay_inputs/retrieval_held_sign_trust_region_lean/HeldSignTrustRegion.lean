import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.LinearAlgebra.Isomorphisms
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped InnerProductSpace

namespace KAM.HeldSignTrustRegion

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- A centered fit prediction budget, possibly with unconstrained parameter directions. -/
def Admissible (L : E →ₗ[ℝ] F) (p : E) (ρ : ℝ) (w : E) : Prop :=
  ‖L (w - p)‖ ≤ ρ

/-- If the central fitted vector is a least-squares projection, its irreducible residual and
allowed fit-output perturbation have an exact squared budget decomposition. -/
theorem residual_budget_decomposition (L : E →ₗ[ℝ] F) (p w : E) (y : F)
    (hproj : ∀ x, ⟪L x, L p-y⟫_ℝ = 0) :
    ‖L w-y‖ ^ 2 = ‖L (w-p)‖ ^ 2 + ‖L p-y‖ ^ 2 := by
  have he : L (w-p) + (L p-y) = L w-y := by
    rw [map_sub]
    abel
  calc
    ‖L w-y‖ ^ 2 = ‖L (w-p) + (L p-y)‖ ^ 2 := by rw [he]
    _ = ‖L (w-p)‖ ^ 2 + ‖L p-y‖ ^ 2 := by
      simpa only [pow_two] using norm_add_sq_eq_norm_sq_add_norm_sq_real (hproj (w-p))

/-- Any observation-space representative gives a deterministic held perturbation bound. -/
theorem upper_abs_bound (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p w : E) (ρ : ℝ)
    (u : F) (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) (hw : Admissible L p ρ w) :
    |f w - f p| ≤ ρ * ‖u‖ := by
  have he : f w - f p = ⟪u, L (w-p)⟫_ℝ := by rw [← map_sub, hrepr]
  rw [he]
  calc
    |⟪u, L (w - p)⟫_ℝ| ≤ ‖u‖ * ‖L (w - p)‖ := abs_real_inner_le_norm _ _
    _ ≤ ‖u‖ * ρ := mul_le_mul_of_nonneg_left hw (norm_nonneg u)
    _ = ρ * ‖u‖ := mul_comm _ _

/-- If the representative is an actual fitted-response direction, every scalar in the
Cauchy--Schwarz interval is attainable, including its endpoints and zero-radius cases. -/
theorem exact_scalar_image (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p : E) (ρ : ℝ)
    (hρ : 0 ≤ ρ) (u : F) (hu_range : u ∈ LinearMap.range L)
    (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) (m : ℝ) :
    (∃ w, Admissible L p ρ w ∧ f w = m) ↔ |m - f p| ≤ ρ * ‖u‖ := by
  constructor
  · rintro ⟨w, hw, rfl⟩
    exact upper_abs_bound L f p w ρ u hrepr hw
  · intro hm
    by_cases hu : u = 0
    · have he : m = f p := sub_eq_zero.mp <| abs_eq_zero.mp (le_antisymm
          (by simpa only [hu, norm_zero, mul_zero] using hm) (abs_nonneg _))
      exact ⟨p, by simpa [Admissible] using hρ, he.symm⟩
    · obtain ⟨v, hv⟩ := hu_range
      have hn : 0 < ‖u‖ := norm_pos_iff.mpr hu
      have hq : 0 < ‖u‖ ^ 2 := sq_pos_of_pos hn
      let a : ℝ := (m - f p) / ‖u‖ ^ 2
      refine ⟨p + a • v, ?_, ?_⟩
      · unfold Admissible
        rw [add_sub_cancel_left, map_smul, hv, norm_smul, Real.norm_eq_abs]
        have he : |a| * ‖u‖ = |m - f p| / ‖u‖ := by
          dsimp [a]
          rw [abs_div, abs_of_pos hq]
          field_simp
        rw [he]
        exact (div_le_iff₀ hn).mpr hm
      · have hfv : f v = ‖u‖ ^ 2 := by rw [hrepr, hv, real_inner_self_eq_norm_sq]
        rw [map_add, map_smul, smul_eq_mul, hfv]
        dsimp [a]
        rw [div_mul_cancel₀ _ hq.ne']
        ring

/-- The strict positive sign is certain exactly when the lower endpoint is positive. -/
theorem forced_positive_iff (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p : E) (ρ : ℝ)
    (hρ : 0 ≤ ρ) (u : F) (hu_range : u ∈ LinearMap.range L)
    (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) :
    (∀ w, Admissible L p ρ w → 0 < f w) ↔ ρ * ‖u‖ < f p := by
  constructor
  · intro hall
    obtain ⟨w, hw, hm⟩ := (exact_scalar_image L f p ρ hρ u hu_range hrepr
      (f p - ρ * ‖u‖)).mpr (by rw [sub_sub_cancel_left, abs_neg, abs_of_nonneg
        (mul_nonneg hρ (norm_nonneg _))])
    have hp := hall w hw
    linarith
  · intro h w hw
    have hlo := (abs_le.mp (upper_abs_bound L f p w ρ u hrepr hw)).1
    linarith

/-- The strict negative sign is certain exactly when the upper endpoint is negative. -/
theorem forced_negative_iff (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p : E) (ρ : ℝ)
    (hρ : 0 ≤ ρ) (u : F) (hu_range : u ∈ LinearMap.range L)
    (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) :
    (∀ w, Admissible L p ρ w → f w < 0) ↔ f p + ρ * ‖u‖ < 0 := by
  constructor
  · intro hall
    obtain ⟨w, hw, hm⟩ := (exact_scalar_image L f p ρ hρ u hu_range hrepr
      (f p + ρ * ‖u‖)).mpr (by rw [add_sub_cancel_left, abs_of_nonneg
        (mul_nonneg hρ (norm_nonneg _))])
    simpa only [hm] using hall w hw
  · intro h w hw
    have hhi := (abs_le.mp (upper_abs_bound L f p w ρ u hrepr hw)).2
    linarith

/-- An interval touching zero already admits an exact tie. -/
theorem feasible_tie_iff (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p : E) (ρ : ℝ)
    (hρ : 0 ≤ ρ) (u : F) (hu_range : u ∈ LinearMap.range L)
    (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) :
    (∃ w, Admissible L p ρ w ∧ f w = 0) ↔ |f p| ≤ ρ * ‖u‖ := by
  simpa only [zero_sub, abs_neg] using exact_scalar_image L f p ρ hρ u hu_range hrepr 0

/-- A bounded feasible interval admits both strict signs exactly when zero is in its interior. -/
theorem feasible_opposite_signs_iff (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p : E) (ρ : ℝ)
    (hρ : 0 ≤ ρ) (u : F) (hu_range : u ∈ LinearMap.range L)
    (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) :
    (∃ wpos wneg, Admissible L p ρ wpos ∧ Admissible L p ρ wneg ∧
      0 < f wpos ∧ f wneg < 0) ↔ |f p| < ρ * ‖u‖ := by
  constructor
  · rintro ⟨wpos, wneg, hp, hn, hfp, hfn⟩
    have hup := (abs_le.mp (upper_abs_bound L f p wpos ρ u hrepr hp)).2
    have hlow := (abs_le.mp (upper_abs_bound L f p wneg ρ u hrepr hn)).1
    exact abs_lt.mpr ⟨by linarith, by linarith⟩
  · intro hc
    have hs := abs_lt.mp hc
    have hrad := mul_nonneg hρ (norm_nonneg u)
    obtain ⟨wpos, hp, hfp⟩ := (exact_scalar_image L f p ρ hρ u hu_range hrepr
      (f p + ρ * ‖u‖)).mpr (by rw [add_sub_cancel_left, abs_of_nonneg hrad])
    obtain ⟨wneg, hn, hfn⟩ := (exact_scalar_image L f p ρ hρ u hu_range hrepr
      (f p - ρ * ‖u‖)).mpr (by rw [sub_sub_cancel_left, abs_neg, abs_of_nonneg hrad])
    exact ⟨wpos, wneg, hp, hn, by linarith [hs.1], by linarith [hs.2]⟩

/-- A held-sensitive null direction leaves the exact fit observations completely unchanged. -/
theorem fixed_fit_attains_any_margin (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p v : E)
    (hv : L v = 0) (hfv : f v ≠ 0) (m : ℝ) : ∃ w, L w = L p ∧ f w = m := by
  let a : ℝ := (m - f p) / f v
  refine ⟨p + a • v, ?_, ?_⟩
  · simp [hv]
  · rw [map_add, map_smul, smul_eq_mul]
    dsimp [a]
    rw [div_mul_cancel₀ _ hfv]
    ring

/-- Opposite strict signs can agree on every fit observation, including at radius zero. -/
theorem opposite_fit_indistinguishable (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p v : E)
    (hv : L v = 0) (hfv : f v ≠ 0) :
    ∃ wpos wneg, L wpos = L p ∧ L wneg = L p ∧ f wpos = 1 ∧ f wneg = -1 := by
  obtain ⟨u, hu, hfu⟩ := fixed_fit_attains_any_margin L f p v hv hfv 1
  obtain ⟨w, hw, hfw⟩ := fixed_fit_attains_any_margin L f p v hv hfv (-1)
  exact ⟨u, w, hu, hw, hfu, hfw⟩

/-- When a representative exists, two parameter vectors with identical fit outputs have
identical held scores. -/
theorem same_fit_same_margin (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p w : E)
    (u : F) (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) (h : L w = L p) :
    f w = f p := by rw [hrepr w, hrepr p, h]

/-- The bounded-representable and arbitrary-exact-fit branches cannot coexist. -/
theorem repr_excludes_arbitrary_exact_fit (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p : E)
    (u : F) (hrepr : ∀ x, f x = ⟪u, L x⟫_ℝ) :
    ¬ (∀ m, ∃ w, L w = L p ∧ f w = m) := by
  intro hall
  obtain ⟨w, hL, hfw⟩ := hall (f p + 1)
  have he := same_fit_same_margin L f p w u hrepr hL
  linarith

/-- Range restriction fixes the representer uniquely even for deficient fit operators. -/
theorem range_representer_unique (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (u v : F)
    (hu : u ∈ LinearMap.range L) (hv : v ∈ LinearMap.range L)
    (hfu : ∀ x, f x = ⟪u, L x⟫_ℝ) (hfv : ∀ x, f x = ⟪v, L x⟫_ℝ) : u = v := by
  obtain ⟨x, hx⟩ := (LinearMap.range L).sub_mem hu hv
  have h := (hfu x).symm.trans (hfv x)
  rw [hx] at h
  have hz : ⟪u-v, u-v⟫_ℝ = 0 := by rw [inner_sub_left, h, sub_self]
  exact sub_eq_zero.mp (inner_self_eq_zero.mp hz)

/-- Any out-of-range part of an otherwise valid representer only increases its norm. -/
theorem representer_squared_norm_excess (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (u g : F)
    (hu : u ∈ LinearMap.range L)
    (hfu : ∀ x, f x = ⟪u, L x⟫_ℝ) (hfg : ∀ x, f x = ⟪g, L x⟫_ℝ) :
    ‖g‖ ^ 2 = ‖u‖ ^ 2 + ‖g-u‖ ^ 2 := by
  obtain ⟨x, hx⟩ := hu
  have hEq := (hfg x).symm.trans (hfu x)
  rw [hx] at hEq
  have horth : ⟪u, g-u⟫_ℝ = 0 := by rw [real_inner_comm, inner_sub_left, hEq, sub_self]
  calc
    ‖g‖ ^ 2 = ‖u + (g-u)‖ ^ 2 := by rw [add_sub_cancel]
    _ = ‖u‖ ^ 2 + ‖g-u‖ ^ 2 := by
      simpa only [pow_two] using norm_add_sq_eq_norm_sq_add_norm_sq_real horth

/-- In finite-dimensional observation space, vanishing on the fit kernel suffices for a
range representative. The parameter space need not be finite-dimensional. -/
theorem range_repr_of_annihilates_kernel [FiniteDimensional ℝ F]
    (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (hk : ∀ x, L x = 0 → f x = 0) :
    ∃ u ∈ LinearMap.range L, ∀ x, f x = ⟪u, L x⟫_ℝ := by
  let K := LinearMap.range L
  have hle : LinearMap.ker L ≤ LinearMap.ker f := fun x hx => hk x hx
  let g : K →ₗ[ℝ] ℝ := ((LinearMap.ker L).liftQ f hle).comp L.quotKerEquivRange.symm.toLinearMap
  haveI : CompleteSpace K := FiniteDimensional.complete ℝ K
  obtain ⟨u, hu⟩ := (InnerProductSpace.toDual ℝ K).surjective g.toContinuousLinearMap
  refine ⟨u.val, u.property, ?_⟩
  intro x
  let v : K := ⟨L x, LinearMap.mem_range_self L x⟩
  have hv := congrArg (fun (q : StrongDual ℝ K) => q v) hu
  change InnerProductSpace.toDual ℝ K u v = g v at hv
  rw [InnerProductSpace.toDual_apply] at hv
  have hg : g v = f x := by
    change (LinearMap.ker L).liftQ f hle (L.quotKerEquivRange.symm v) = f x
    change (LinearMap.ker L).liftQ f hle (L.quotKerEquivRange.symm ⟨L x, _⟩) = f x
    rw [LinearMap.quotKerEquivRange_symm_apply_image]
    rfl
  change ⟪u, v⟫_ℝ = g v at hv
  rw [hg] at hv
  exact hv.symm

/-- Exhaustive finite-response dichotomy between the sharp bounded interval and exact-fit
unobservability. The two cases are exclusive by `repr_excludes_arbitrary_exact_fit`. -/
theorem interval_or_arbitrary_at_exact_fit [FiniteDimensional ℝ F]
    (L : E →ₗ[ℝ] F) (f : E →ₗ[ℝ] ℝ) (p : E) (ρ : ℝ) (hρ : 0 ≤ ρ) :
    (∃ u ∈ LinearMap.range L, (∀ x, f x = ⟪u, L x⟫_ℝ) ∧
      ∀ m, (∃ w, Admissible L p ρ w ∧ f w = m) ↔ |m - f p| ≤ ρ * ‖u‖) ∨
    (∀ m, ∃ w, L w = L p ∧ f w = m) := by
  classical
  by_cases hk : ∀ x, L x = 0 → f x = 0
  · obtain ⟨u, hu, hrepr⟩ := range_repr_of_annihilates_kernel L f hk
    exact .inl ⟨u, hu, hrepr, exact_scalar_image L f p ρ hρ u hu hrepr⟩
  · push_neg at hk
    obtain ⟨v, hv, hfv⟩ := hk
    exact .inr (fixed_fit_attains_any_margin L f p v hv hfv)

end KAM.HeldSignTrustRegion
