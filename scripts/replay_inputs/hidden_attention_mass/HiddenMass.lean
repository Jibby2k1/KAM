import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.HiddenMass

open scoped InnerProductSpace BigOperators

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable (E : Submodule ℝ V) [E.HasOrthogonalProjection]

/-- Only the projected statistic contributes to any allowed edit. -/
theorem projected_statistic (l δ : V) (hδ : δ ∈ E) :
    ⟪l, δ⟫_ℝ = ⟪E.starProjection l, δ⟫_ℝ := by
  have h := E.inner_left_of_mem_orthogonal hδ (E.sub_starProjection_mem_orthogonal l)
  rwa [inner_sub_left, sub_eq_zero] at h

/-- Every point of the symmetrical support interval is attainable, even at radius zero. -/
theorem score_ball_iff (l : V) {r x : ℝ} (hr : 0 ≤ r) :
    (∃ δ ∈ E, ‖δ‖ ≤ r ∧ ⟪l, δ⟫_ℝ = x) ↔ |x| ≤ r * ‖E.starProjection l‖ := by
  constructor
  · rintro ⟨δ, hδ, hdose, rfl⟩
    rw [projected_statistic E l δ hδ]
    calc
      |⟪E.starProjection l, δ⟫_ℝ| ≤ ‖E.starProjection l‖ * ‖δ‖ := abs_real_inner_le_norm _ _
      _ ≤ r * ‖E.starProjection l‖ := by
        rw [mul_comm r]
        exact mul_le_mul_of_nonneg_left hdose (norm_nonneg _)
  · intro hx
    let z := E.starProjection l
    by_cases hz : z = 0
    · have hx0 : x = 0 := by
        have hh : |x| ≤ 0 := by simpa [← show z = E.starProjection l from rfl, hz] using hx
        exact abs_eq_zero.mp (le_antisymm hh (abs_nonneg _))
      exact ⟨0, E.zero_mem, by simpa, by simp [hx0]⟩
    · have hzn : 0 < ‖z‖ := norm_pos_iff.mpr hz
      let a := x / ‖z‖ ^ 2
      have hδ : a • z ∈ E := E.smul_mem a (E.starProjection_apply_mem l)
      refine ⟨a • z, hδ, ?_, ?_⟩
      · rw [norm_smul, Real.norm_eq_abs]
        change |x / ‖z‖ ^ 2| * ‖z‖ ≤ r
        rw [abs_div, abs_of_nonneg (sq_nonneg ‖z‖)]
        have hsq : 0 < ‖z‖ ^ 2 := sq_pos_of_pos hzn
        calc
          |x| / ‖z‖ ^ 2 * ‖z‖ ≤ (r * ‖z‖) / ‖z‖ ^ 2 * ‖z‖ :=
            mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hx hsq.le) hzn.le
          _ = r := by field_simp
      · rw [projected_statistic E l _ hδ, inner_smul_right, ← show z = E.starProjection l from rfl,
            real_inner_self_eq_norm_sq]
        change x / ‖z‖ ^ 2 * ‖z‖ ^ 2 = x
        field_simp

/-- A positive-radius hidden edit can alter the statistic exactly when its projection is nonzero. -/
theorem invariant_iff_orthogonal (l : V) {r : ℝ} (hr : 0 < r) :
    (∀ δ ∈ E, ‖δ‖ ≤ r → ⟪l, δ⟫_ℝ = 0) ↔ l ∈ Eᗮ := by
  constructor
  · intro h
    let z := E.starProjection l
    have hnon : 0 ≤ r * ‖z‖ := mul_nonneg hr.le (norm_nonneg _)
    have hbound : |r * ‖z‖| ≤ r * ‖E.starProjection l‖ := (abs_of_nonneg hnon).le
    obtain ⟨δ, hd, hnorm, hscore⟩ := (score_ball_iff E l hr.le).2 hbound
    have hzprod : r * ‖z‖ = 0 := hscore.symm.trans (h δ hd hnorm)
    have hz : z = 0 := norm_eq_zero.mp ((mul_eq_zero.mp hzprod).resolve_left hr.ne')
    simpa [← show z = E.starProjection l from rfl, hz] using E.sub_starProjection_mem_orthogonal l
  · intro h δ hδ _
    exact E.inner_left_of_mem_orthogonal hδ h

/-- Pointwise nonnegativity of one coordinate on the entire edit ball. -/
theorem coordinate_ball_iff (e : V) (p : ℝ) {r : ℝ} (hr : 0 ≤ r) :
    (∀ δ ∈ E, ‖δ‖ ≤ r → 0 ≤ p + ⟪e, δ⟫_ℝ) ↔ r * ‖E.starProjection e‖ ≤ p := by
  constructor
  · intro h
    have hn : 0 ≤ r * ‖E.starProjection e‖ := mul_nonneg hr (norm_nonneg _)
    have ht : |-(r * ‖E.starProjection e‖)| ≤ r * ‖E.starProjection e‖ := by
      rw [abs_neg, abs_of_nonneg hn]
    obtain ⟨δ, hδ, hdose, hscore⟩ := (score_ball_iff E e hr).2 ht
    have hs := h δ hδ hdose
    linarith
  · intro h δ hδ hdose
    have hs := (score_ball_iff E e hr).1 ⟨δ, hδ, hdose, rfl⟩
    linarith [(abs_le.mp hs).1]

/-- The full ball stays nonnegative exactly at the simultaneous coordinate caps. -/
theorem coordinatewise_ball_iff {ι : Type*} (e : ι → V) (p : ι → ℝ)
    {r : ℝ} (hr : 0 ≤ r) :
    (∀ δ ∈ E, ‖δ‖ ≤ r → ∀ i, 0 ≤ p i + ⟪e i, δ⟫_ℝ) ↔
      ∀ i, r * ‖E.starProjection (e i)‖ ≤ p i := by
  constructor
  · intro h i
    exact (coordinate_ball_iff E (e i) (p i) hr).1 (fun δ hd hδ => h δ hd hδ i)
  · intro h δ hd hδ i
    exact (coordinate_ball_iff E (e i) (p i) hr).2 (h i) δ hd hδ

/-- The finite minimum over just positive sensitivities, in ratio form including the endpoints. -/
theorem finite_radius_iff {ι : Type*} [Fintype ι] (p a : ι → ℝ)
    (hp : ∀ i, 0 ≤ p i) (ha : ∀ i, 0 ≤ a i) (r : ℝ) :
    (∀ i, r * a i ≤ p i) ↔ ∀ i, 0 < a i → r ≤ p i / a i := by
  constructor
  · intro h i hi
    exact (le_div_iff₀ hi).2 (h i)
  · intro h i
    rcases eq_or_lt_of_le (ha i) with hz | hi
    · simpa [← hz] using hp i
    · exact (le_div_iff₀ hi).1 (h i hi)

/-- A nonempty active ratio set has an attained, exact global cap. -/
theorem finite_minimum_radius_iff {ι : Type*} [Fintype ι] (p a : ι → ℝ)
    (hp : ∀ i, 0 ≤ p i) (ha : ∀ i, 0 ≤ a i) (r : ℝ)
    (h : ((Finset.univ.filter fun i => 0 < a i).image fun i => p i / a i).Nonempty) :
    (∀ i, r * a i ≤ p i) ↔
      r ≤ ((Finset.univ.filter fun i => 0 < a i).image fun i => p i / a i).min' h := by
  rw [finite_radius_iff p a hp ha]
  constructor
  · intro hall
    apply Finset.le_min'
    intro y hy
    obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hy
    exact hall i (Finset.mem_filter.mp hi).2
  · intro hcap i hi
    exact hcap.trans (Finset.min'_le _ _ (Finset.mem_image.mpr
      ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩, rfl⟩))

variable {Y : Type*} [NormedAddCommGroup Y] [NormedSpace ℝ Y]

/-- A hidden edit preserves all linear coordinates of the recorded write-and-row-sum map. -/
theorem kernel_preserves_map (A : V →ₗ[ℝ] Y) (p δ : V) (hδ : δ ∈ LinearMap.ker A) :
    A (p + δ) = A p := by
  rw [map_add, LinearMap.mem_ker.mp hδ, add_zero]

/-- Exact orthogonal split and a coordinate-calibrated absolute support bound under write tolerance. -/
theorem tolerated_split (T : V →ₗ[ℝ] Y) (l z u e w : V) {r ε σ : ℝ}
    (hr : 0 ≤ r) (hσ : 0 < σ) (hdose : ‖e + w‖ ≤ r) (hwrite : ‖T (e + w)‖ ≤ ε)
    (he : T e = 0) (hsens : σ * ‖w‖ ≤ ‖T w‖)
    (hew : ⟪e, w⟫_ℝ = 0) (hle : ⟪l, e⟫_ℝ = ⟪z, e⟫_ℝ)
    (hlw : ⟪l, w⟫_ℝ = ⟪u, w⟫_ℝ) :
    ‖e‖ ^ 2 + ‖w‖ ^ 2 ≤ r ^ 2 ∧ ‖w‖ ≤ ε / σ ∧
      |⟪l, e + w⟫_ℝ| ≤ ‖z‖ * ‖e‖ + ‖u‖ * ‖w‖ := by
  have hsq := norm_add_sq_real e w
  rw [hew, mul_zero, add_zero] at hsq
  have hrad : ‖e‖ ^ 2 + ‖w‖ ^ 2 ≤ r ^ 2 := by
    rw [← hsq]
    nlinarith [norm_nonneg (e + w), mul_nonneg (sub_nonneg.mpr hdose) (add_nonneg hr (norm_nonneg (e + w)))]
  rw [map_add, he, zero_add] at hwrite
  have hw : ‖w‖ ≤ ε / σ := (le_div_iff₀ hσ).2 (by rw [mul_comm]; exact hsens.trans hwrite)
  refine ⟨hrad, hw, ?_⟩
  rw [inner_add_right, hle, hlw]
  exact (abs_add_le _ _).trans (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))

/-- Write tolerance leaves less Euclidean dose for the hidden component. -/
theorem tolerated_support (T : V →ₗ[ℝ] Y) (l z u e w : V) {r ε σ : ℝ}
    (hr : 0 ≤ r) (hσ : 0 < σ) (hdose : ‖e + w‖ ≤ r) (hwrite : ‖T (e + w)‖ ≤ ε)
    (he : T e = 0) (hsens : σ * ‖w‖ ≤ ‖T w‖)
    (hew : ⟪e, w⟫_ℝ = 0) (hle : ⟪l, e⟫_ℝ = ⟪z, e⟫_ℝ)
    (hlw : ⟪l, w⟫_ℝ = ⟪u, w⟫_ℝ) :
    ‖w‖ ≤ min r (ε / σ) ∧
    |⟪l, e + w⟫_ℝ| ≤ ‖z‖ * Real.sqrt (r ^ 2 - ‖w‖ ^ 2) + ‖u‖ * ‖w‖ := by
  obtain ⟨hd, hw, h⟩ := tolerated_split T l z u e w hr hσ hdose hwrite he hsens hew hle hlw
  have hwsq : ‖w‖ ^ 2 ≤ r ^ 2 := by linarith [sq_nonneg ‖e‖]
  have hesq : ‖e‖ ≤ Real.sqrt (r ^ 2 - ‖w‖ ^ 2) :=
    (Real.le_sqrt (norm_nonneg _) (sub_nonneg.mpr hwsq)).2 (by linarith)
  exact ⟨le_min (le_of_sq_le_sq hwsq hr) hw,
    h.trans (add_le_add_right (mul_le_mul_of_nonneg_left hesq (norm_nonneg _)) _)⟩

section AttentionRow

variable {ι : Type*} [Fintype ι]

/-- Stacks the conserved probability sum and the actual one-head value read. -/
def headMap (values : ι → Y) : EuclideanSpace ℝ ι →ₗ[ℝ] ℝ × Y where
  toFun x := (∑ i, x i, ∑ i, x i • values i)
  map_add' x y := by
    change ((∑ i, (x i + y i)), ∑ i, (x i + y i) • values i) =
      ((∑ i, x i) + ∑ i, y i, (∑ i, x i • values i) + ∑ i, y i • values i)
    simp only [add_smul, Finset.sum_add_distrib]
  map_smul' c x := by
    change ((∑ i, c * x i), ∑ i, (c * x i) • values i) =
      (c * (∑ i, x i), c • ∑ i, x i • values i)
    simp only [Finset.mul_sum, Finset.smul_sum, mul_smul]

/-- Actual finite attention coordinate test, with no extra existence premise for projection. -/
theorem head_simplex_radius_iff [DecidableEq ι] (values : ι → Y) (p : EuclideanSpace ℝ ι) {r : ℝ}
    (hr : 0 ≤ r) :
    (∀ δ ∈ LinearMap.ker (headMap values), ‖δ‖ ≤ r → ∀ i, 0 ≤ p i + δ i) ↔
      ∀ i, r * ‖(LinearMap.ker (headMap values)).starProjection
                (EuclideanSpace.single i 1)‖ ≤ p i := by
  have hs := coordinatewise_ball_iff (LinearMap.ker (headMap values))
    (fun i => EuclideanSpace.single i 1) (fun i => p i) hr
  simpa only [EuclideanSpace.inner_single_left, map_one, one_mul] using hs

/-- Probability sum and fixed value write are unchanged, even on the boundary of the simplex. -/
theorem head_edits_preserve_sum_and_read (values : ι → Y)
    (p δ : EuclideanSpace ℝ ι) (hδ : δ ∈ LinearMap.ker (headMap values)) :
    (∑ i, (p + δ) i) = (∑ i, p i) ∧
      (∑ i, (p + δ) i • values i) = ∑ i, p i • values i := by
  exact ⟨congrArg Prod.fst (kernel_preserves_map (headMap values) p δ hδ),
    congrArg Prod.snd (kernel_preserves_map (headMap values) p δ hδ)⟩

end AttentionRow

end KAM.HiddenMass
