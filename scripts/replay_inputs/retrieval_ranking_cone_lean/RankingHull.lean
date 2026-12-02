import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Push

open scoped BigOperators InnerProductSpace

namespace KAM.RankingHull

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A zero convex combination of the pooled oriented comparison features. -/
def ZeroWitness (features : Finset E) : Prop :=
  ∃ a : E → ℝ, (∀ x ∈ features, 0 ≤ a x) ∧
    (∑ x ∈ features, a x) = 1 ∧ ∑ x ∈ features, a x • x = 0

/-- Duplicate features do not affect these deterministic simultaneous inequalities. -/
theorem zero_witness_iff_origin_mem_hull (features : Finset E) :
    ZeroWitness features ↔ (0 : E) ∈ convexHull ℝ (features : Set E) := by
  exact Finset.mem_convexHull'.symm

/-- Any common lower bound on the margins extends to the entire convex hull. -/
theorem margin_le_inner_of_mem_hull
    (features : Finset E) (w p : E) (γ : ℝ)
    (hp : p ∈ convexHull ℝ (features : Set E))
    (hall : ∀ x ∈ features, γ ≤ ⟪w, x⟫_ℝ) :
    γ ≤ ⟪w, p⟫_ℝ := by
  obtain ⟨a, ha, hsum, rfl⟩ := Finset.mem_convexHull'.mp hp
  rw [inner_sum]
  simp_rw [real_inner_smul_right]
  calc
    γ = ∑ x ∈ features, a x * γ := by rw [← Finset.sum_mul, hsum, one_mul]
    _ ≤ ∑ x ∈ features, a x * ⟪w, x⟫_ℝ :=
      Finset.sum_le_sum fun x hx => mul_le_mul_of_nonneg_left (hall x hx) (ha x hx)

/-- A certificate forbids even an unbounded scorer from giving every constraint a strict margin. -/
theorem zero_witness_forbids_strict
    (features : Finset E) (hh : ZeroWitness features) (w : E) :
    ¬ (∀ x ∈ features, 0 < ⟪w, x⟫_ℝ) := by
  intro h
  obtain ⟨a, ha, hs, hz⟩ := hh
  have hterm (x : E) (hx : x ∈ features) : 0 ≤ a x * ⟪w, x⟫_ℝ :=
    mul_nonneg (ha x hx) (h x hx).le
  have hsome : ∃ x ∈ features, 0 < a x := by
    by_contra! hz'
    have hz'' : ∀ x ∈ features, a x = 0 := fun x hx => le_antisymm (hz' x hx) (ha x hx)
    have : (∑ x ∈ features, a x) = 0 := Finset.sum_eq_zero hz''
    linarith
  obtain ⟨x, hx, hax⟩ := hsome
  have hpositive :
      0 < ∑ y ∈ features, a y * ⟪w, y⟫_ℝ :=
    Finset.sum_pos' hterm ⟨x, hx, mul_pos hax (h x hx)⟩
  rw [← Finset.sum_congr rfl (fun _ _ => real_inner_smul_right _ _ _), ← inner_sum, hz,
    inner_zero_right] at hpositive
  exact (lt_irrefl 0) hpositive

/-- The nonempty finite feature hull has a nearest point to zero, which supports the hull. -/
theorem exists_nearest_support
    (features : Finset E) (hne : features.Nonempty) :
    ∃ p ∈ convexHull ℝ (features : Set E),
      (∀ x ∈ convexHull ℝ (features : Set E), ‖p‖ ≤ ‖x‖) ∧
      ∀ x ∈ convexHull ℝ (features : Set E), ‖p‖ ^ 2 ≤ ⟪p, x⟫_ℝ := by
  let hull := convexHull ℝ (features : Set E)
  have hconv : Convex ℝ hull := convex_convexHull _ _
  have hcomp : IsCompact hull := features.finite_toSet.isCompact_convexHull
  obtain ⟨z, hz⟩ := hne
  have hullne : hull.Nonempty := ⟨z, subset_convexHull ℝ _ (Finset.mem_coe.mpr hz)⟩
  obtain ⟨p, hp, hi⟩ := exists_norm_eq_iInf_of_complete_convex hullne hcomp.isComplete hconv (0 : E)
  refine ⟨p, hp, ?_, ?_⟩
  · intro x hx
    have hb : BddBelow (Set.range fun z : hull => ‖(0 : E) - z‖) :=
      ⟨0, Set.forall_mem_range.2 fun _ => norm_nonneg _⟩
    have hpx := ciInf_le hb (⟨x, hx⟩ : hull)
    rw [← hi] at hpx
    simpa only [zero_sub, norm_neg] using hpx
  · intro x hx
    have hi' := (norm_eq_iInf_iff_real_inner_le_zero hconv hp).mp hi x hx
    rw [zero_sub, inner_neg_left, inner_sub_right, real_inner_self_eq_norm_sq] at hi'
    linarith

/-- The exact best simultaneous margin with norm budget 1 is the distance to the feature hull. -/
theorem sharp_norm_one_margin
    (features : Finset E) (hne : features.Nonempty) :
    ∃ p ∈ convexHull ℝ (features : Set E),
      (∀ x ∈ convexHull ℝ (features : Set E), ‖p‖ ≤ ‖x‖) ∧
      ∀ γ : ℝ, (∃ w : E, ‖w‖ ≤ 1 ∧ ∀ x ∈ features, γ ≤ ⟪w, x⟫_ℝ) ↔ γ ≤ ‖p‖ := by
  obtain ⟨p, hp, hnear, hsupport⟩ := exists_nearest_support features hne
  refine ⟨p, hp, hnear, fun γ => ⟨?_, ?_⟩⟩
  · rintro ⟨w, hw, hall⟩
    calc
      γ ≤ ⟪w, p⟫_ℝ := margin_le_inner_of_mem_hull features w p γ hp hall
      _ ≤ ‖w‖ * ‖p‖ := real_inner_le_norm _ _
      _ ≤ ‖p‖ := by simpa only [one_mul] using mul_le_mul_of_nonneg_right hw (norm_nonneg p)
  · intro hγ
    by_cases h0 : p = 0
    · subst p
      exact ⟨0, by simp, fun x _ => by simpa using hγ⟩
    · have hnorm : 0 < ‖p‖ := norm_pos_iff.mpr h0
      refine ⟨‖p‖⁻¹ • p, ?_, ?_⟩
      · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hnorm),
          inv_mul_cancel₀ hnorm.ne']
      · intro x hx
        have hs := hsupport x (subset_convexHull ℝ _ (Finset.mem_coe.mpr hx))
        calc
          γ ≤ ‖p‖ := hγ
          _ = ‖p‖⁻¹ * ‖p‖ ^ 2 := by rw [pow_two, ← mul_assoc, inv_mul_cancel₀ hnorm.ne', one_mul]
          _ ≤ ‖p‖⁻¹ * ⟪p, x⟫_ℝ := mul_le_mul_of_nonneg_left hs (inv_nonneg.mpr hnorm.le)
          _ = ⟪‖p‖⁻¹ • p, x⟫_ℝ := by rw [real_inner_smul_left]

/-- The obstruction is complete when the scorer may choose any vector in the fixed feature space. -/
theorem strict_feasible_iff_no_zero_witness
    (features : Finset E) (hne : features.Nonempty) :
    (∃ w : E, ∀ x ∈ features, 0 < ⟪w, x⟫_ℝ) ↔ ¬ ZeroWitness features := by
  constructor
  · rintro ⟨w, hw⟩ hz
    exact zero_witness_forbids_strict features hz w hw
  · intro hz
    obtain ⟨p, hp, _, hmargin⟩ := sharp_norm_one_margin features hne
    have hnonzero : p ≠ 0 := fun he => hz ((zero_witness_iff_origin_mem_hull features).mpr (he ▸ hp))
    obtain ⟨w, _, hw⟩ := (hmargin ‖p‖).mpr le_rfl
    exact ⟨w, fun x hx => lt_of_lt_of_le (norm_pos_iff.mpr hnonzero) (hw x hx)⟩

section SharedBilinear

variable {I Q K : Type*} [Fintype I] [Fintype Q] [Fintype K]

noncomputable def bilinearScore (W : Q → K → ℝ) (q : Q → ℝ) (k : K → ℝ) : ℝ :=
  ∑ i, ∑ j, W i j * q i * k j

noncomputable def orientedDifference (q : Q → ℝ) (winner rival : K → ℝ) :
    EuclideanSpace ℝ (Q × K) :=
  WithLp.toLp 2 fun ij => q ij.1 * (winner ij.2 - rival ij.2)

noncomputable def comparisonFeatures (q : I → Q → ℝ) (winner rival : I → K → ℝ) :
    Finset (EuclideanSpace ℝ (Q × K)) := by
  classical
  exact Finset.univ.image fun i => orientedDifference (q i) (winner i) (rival i)

/-- The actual shared bilinear score gap is an inner product on the oriented comparison lift. -/
theorem bilinear_gap_eq_lift_inner (W : Q → K → ℝ) (q : Q → ℝ) (winner rival : K → ℝ) :
    bilinearScore W q winner - bilinearScore W q rival =
      ⟪WithLp.toLp 2 (fun ij : Q × K => W ij.1 ij.2), orientedDifference q winner rival⟫_ℝ := by
  rw [bilinearScore, bilinearScore, PiLp.inner_apply, Fintype.sum_prod_type,
    ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro j _
  change W i j * q i * winner j - W i j * q i * rival j =
    ⟪W i j, q i * (winner j - rival j)⟫_ℝ
  rw [RCLike.inner_apply, RCLike.conj_to_real]
  ring

/-- The alternative applies to arbitrary labeled pairs in blocks using one full bilinear matrix. -/
theorem shared_bilinear_strict_iff_no_zero_witness [Nonempty I]
    (q : I → Q → ℝ) (winner rival : I → K → ℝ) :
    (∃ W : Q → K → ℝ, ∀ i, bilinearScore W (q i) (rival i) <
                              bilinearScore W (q i) (winner i)) ↔
      ¬ ZeroWitness (comparisonFeatures q winner rival) := by
  classical
  have hne : (comparisonFeatures q winner rival).Nonempty :=
    Finset.image_nonempty.mpr Finset.univ_nonempty
  rw [← strict_feasible_iff_no_zero_witness _ hne]
  constructor
  · rintro ⟨W, hW⟩
    refine ⟨WithLp.toLp 2 (fun ij : Q × K => W ij.1 ij.2), ?_⟩
    intro x hx
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hx
    rw [← bilinear_gap_eq_lift_inner]
    exact sub_pos.mpr (hW i)
  · rintro ⟨w, hw⟩
    let W : Q → K → ℝ := fun i j => WithLp.ofLp w (i,j)
    have hW : WithLp.toLp 2 (fun ij : Q × K => W ij.1 ij.2) = w := by
      change WithLp.toLp 2 (WithLp.ofLp w) = w
      simp
    refine ⟨W, fun i => sub_pos.mp ?_⟩
    rw [bilinear_gap_eq_lift_inner, hW]
    exact hw _ (Finset.mem_image.mpr ⟨i, Finset.mem_univ i, rfl⟩)

end SharedBilinear

/-- A rank-one comparison table has zero determinant on every two-by-two minor. -/
theorem rank_one_block_determinant_zero (a b c d : ℝ) :
    (a*c) * (b*d) - (a*d) * (b*c) = 0 := by ring

/-- Each row may be feasible by itself while shared width one cannot realize the signs. -/
theorem crossed_sign_block_forbids_width_one (a b c d : ℝ)
    (hac : 0 < a*c) (had : 0 < a*d) (hbc : 0 < b*c) (hbd : b*d < 0) : False := by
  have hdet := rank_one_block_determinant_zero a b c d
  have hn := mul_neg_of_pos_of_neg hac hbd
  have hp := mul_pos had hbc
  linarith

/-- Unit-margin strict signs are feasible at width two in the same comparison block. -/
theorem crossed_sign_block_width_two_realizes :
    ∃ a b c d : ℝ × ℝ,
      a.1*c.1 + a.2*c.2 = 1 ∧ a.1*d.1 + a.2*d.2 = 1 ∧
      b.1*c.1 + b.2*c.2 = 1 ∧ b.1*d.1 + b.2*d.2 = -1 := by
  exact ⟨(1,0), (0,1), (1,1), (1,-1), by norm_num⟩

/-- A positive rescaling of each oriented feature preserves strict feasibility. -/
theorem row_positive_scale_preserves_strict
    {I : Type*} (features : I → E) (scale : I → ℝ) (hs : ∀ i, 0 < scale i) (w : E) :
    (∀ i, 0 < ⟪w, scale i • features i⟫_ℝ) ↔ ∀ i, 0 < ⟪w, features i⟫_ℝ := by
  constructor
  · intro h i
    have hi := h i
    rw [real_inner_smul_right] at hi
    exact pos_of_mul_pos_right hi (hs i).le
  · intro h i
    rw [real_inner_smul_right]
    exact mul_pos (hs i) (h i)

/-- With an injective common linear feature change, a weighted zero relation is unchanged. -/
theorem weighted_zero_linear_iff
    {I F : Type*} [Fintype I] [AddCommGroup F] [Module ℝ F]
    (features : I → E) (a : I → ℝ) (T : E →ₗ[ℝ] F) (hT : Function.Injective T) :
    (∑ i, a i • T (features i)) = 0 ↔ (∑ i, a i • features i) = 0 := by
  rw [← T.map_zero] at *
  simp only [← LinearMap.map_smul, ← map_sum]
  exact hT.eq_iff

/-- A fixed norm-one scorer keeps all strict comparisons if the movement is below its margin. -/
theorem perturbation_preserves_positive_margin
    {I : Type*} (f g : I → E) (w : E) (γ ε : ℝ)
    (hw : ‖w‖ ≤ 1) (hδ : ∀ i, ‖f i - g i‖ ≤ ε)
    (hmargin : ∀ i, γ ≤ ⟪w, f i⟫_ℝ) (hgap : ε < γ) :
    ∀ i, 0 < ⟪w, g i⟫_ℝ := by
  intro i
  have hdiff : ⟪w, f i - g i⟫_ℝ ≤ ε := calc
    _ ≤ ‖w‖ * ‖f i - g i‖ := real_inner_le_norm _ _
    _ ≤ ‖f i - g i‖ := by
      simpa only [one_mul] using mul_le_mul_of_nonneg_right hw (norm_nonneg _)
    _ ≤ ε := hδ i
  rw [inner_sub_right] at hdiff
  linarith [hmargin i]

/-- A key-energy term can change the comparison lift, unlike a positive score rescaling. -/
theorem central_key_radial_repair :
    (¬ ∃ w : ℝ, 0 < w * (1 - 0) ∧ 0 < w * (1 - 2)) ∧
    (-(1 - 0 : ℝ)^2 < -(1 - 1 : ℝ)^2 ∧ -(1 - 2 : ℝ)^2 < -(1 - 1 : ℝ)^2) := by
  constructor
  · rintro ⟨w, hw0, hw2⟩
    norm_num at hw0 hw2
    linarith
  · norm_num

end KAM.RankingHull
