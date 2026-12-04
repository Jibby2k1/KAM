import ReaderValueCapacity
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-! Exact matched-radius controls and finite-issue accounting for a frozen scalar reader. -/

namespace KAM.ProjectedGradientControls

open KAM.ReaderValueCapacity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def ascent (r : ℝ) (g : E) : E := (r / ‖g‖) • g
noncomputable def fraction (g p : E) : ℝ := ‖p‖ / ‖g‖
noncomputable def cosine (x y : E) : ℝ := inner ℝ x y / (‖x‖ * ‖y‖)

theorem ascent_exact_radius (r : ℝ) (g : E) (hr : 0 ≤ r) (hg : g ≠ 0) :
    ‖ascent r g‖ = r := by
  have normPos : 0 < ‖g‖ := norm_pos_iff.mpr hg
  rw [ascent,norm_smul,Real.norm_eq_abs,abs_of_nonneg (div_nonneg hr normPos.le),
    div_mul_cancel₀ _ normPos.ne']

private theorem self_ascent_slope (r : ℝ) (g : E) (hg : g ≠ 0) :
    inner ℝ g (ascent r g) = r * ‖g‖ := by
  rw [ascent,real_inner_smul_right,real_inner_self_eq_norm_sq]
  field_simp [norm_ne_zero_iff.mpr hg]

/-- Matched full/nominal rays attain the sharp bounds on the same sphere. -/
theorem matched_ascent_controls {S : Submodule ℝ E} (r : ℝ) (g p : E)
    (hr : 0 ≤ r) (hg : g ≠ 0) (hp : p ≠ 0) (mem : p ∈ S)
    (orth : ∀ v ∈ S, inner ℝ (g-p) v = 0) :
    ‖ascent r g‖ = r ∧ ‖ascent r p‖ = r ∧ ascent r p ∈ S ∧
      inner ℝ g (ascent r g) = r*‖g‖ ∧ inner ℝ g (ascent r p) = r*‖p‖ ∧
      (∀ u : E, ‖u‖ ≤ r → inner ℝ g u ≤ r*‖g‖) ∧
      (∀ u ∈ S, ‖u‖ ≤ r → inner ℝ g u ≤ r*‖p‖) := by
  have spanMem : ascent r p ∈ S := S.smul_mem _ mem
  refine ⟨ascent_exact_radius r g hr hg, ascent_exact_radius r p hr hp, spanMem,
    self_ascent_slope r g hg, ?_, ?_, ?_⟩
  · rw [inner_eq_projected orth spanMem]
    exact self_ascent_slope r p hp
  · intro u hu
    calc
      _ ≤ ‖g‖ * ‖u‖ := real_inner_le_norm _ _
      _ ≤ ‖g‖ * r := mul_le_mul_of_nonneg_left hu (norm_nonneg _)
      _ = _ := mul_comm ..
  · exact fun u hm hu => first_order_upper orth hm hu

/-- The cosine between exactly matched controls is the accessible norm ratio. -/
theorem oracle_angle {S : Submodule ℝ E} (r : ℝ) (g p : E)
    (hr : 0 < r) (hg : g ≠ 0) (hp : p ≠ 0) (mem : p ∈ S)
    (orth : ∀ v ∈ S, inner ℝ (g-p) v = 0) :
    cosine (ascent r g) (ascent r p) = fraction g p := by
  rw [cosine,ascent_exact_radius r g hr.le hg,ascent_exact_radius r p hr.le hp,
    fraction,ascent,ascent,real_inner_smul_left,real_inner_smul_right,
    inner_eq_projected orth mem,real_inner_self_eq_norm_sq]
  field_simp [hr.ne',norm_ne_zero_iff.mpr hg,norm_ne_zero_iff.mpr hp]

/-- Their squared chord on the matched sphere is determined by the same ratio. -/
theorem oracle_distance {S : Submodule ℝ E} (r : ℝ) (g p : E)
    (hr : 0 < r) (hg : g ≠ 0) (hp : p ≠ 0) (mem : p ∈ S)
    (orth : ∀ v ∈ S, inner ℝ (g-p) v = 0) :
    ‖ascent r g - ascent r p‖^2 = 2*r^2*(1-fraction g p) := by
  have angle := oracle_angle r g p hr hg hp mem orth
  rw [cosine,ascent_exact_radius r g hr.le hg,ascent_exact_radius r p hr.le hp,
      div_eq_iff (mul_ne_zero hr.ne' hr.ne')] at angle
  rw [norm_sub_sq_real,ascent_exact_radius r g hr.le hg,ascent_exact_radius r p hr.le hp,angle]
  ring

/-- At a common positive radius, capacity and alignment have separate
    nonnegative contributions to the deficit of any in-span donor. -/
theorem matched_regret_decomposition {S : Submodule ℝ E} (r : ℝ) (g p u : E)
    (hr : 0 < r) (hg : g ≠ 0) (hp : p ≠ 0) (mem : p ∈ S) (hu : u ∈ S)
    (hNorm : ‖u‖ = r) (orth : ∀ v ∈ S, inner ℝ (g-p) v = 0) :
    1 - inner ℝ g u / (r*‖g‖) = (1-fraction g p) + fraction g p*(1-cosine p u) ∧
      0 ≤ 1-fraction g p ∧ 0 ≤ fraction g p*(1-cosine p u) := by
  have unonzero : u ≠ 0 := by
    intro hz
    rw [hz,norm_zero] at hNorm
    linarith
  have gain := relative_gain_factors orth hu hp hg unonzero
  change inner ℝ g u / (‖g‖*‖u‖) = fraction g p * cosine p u at gain
  rw [hNorm, mul_comm ‖g‖ r] at gain
  have range : ‖p‖ ≤ ‖g‖ := by
    have split := orthogonal_capacity_decomposition mem orth
    nlinarith only [split, sq_nonneg ‖g-p‖, norm_nonneg g, norm_nonneg p]
  have gp := norm_pos_iff.mpr hg
  have pp := norm_pos_iff.mpr hp
  have up := norm_pos_iff.mpr unonzero
  refine ⟨?_, ?_, ?_⟩
  · rw [gain]
    ring
  · exact sub_nonneg.mpr ((div_le_one gp).mpr range)
  · exact mul_nonneg (div_nonneg pp.le gp.le)
      (sub_nonneg.mpr ((div_le_one (mul_pos pp up)).mpr (real_inner_le_norm _ _)))

/-- If projection is zero there is no preferred ascent axis. Every feasible
    same-radius in-span control is first-order null; existence only needs a nontrivial span. -/
theorem zero_projection_sphere {S : Submodule ℝ E} (r : ℝ) (g : E) (hr : 0 < r)
    (orth : ∀ v ∈ S, inner ℝ g v = 0) :
    (∀ u ∈ S, ‖u‖ = r → inner ℝ g u = 0) ∧
      ((∃ u ∈ S, ‖u‖ = r) ↔ ∃ u ∈ S, u ≠ 0) := by
  refine ⟨fun u hu _ => orth u hu, ?_⟩
  constructor
  · rintro ⟨u,hu,exactRadius⟩
    refine ⟨u,hu,?_⟩
    intro hz
    rw [hz,norm_zero] at exactRadius
    linarith
  · rintro ⟨u,hu,hn⟩
    exact ⟨ascent r u, S.smul_mem _ hu, ascent_exact_radius r u hr.le hn⟩

/-- Achieved radius and direction jointly recover the actual ray mismatch. -/
theorem realized_radius_angle_error (r : ℝ) (unit issued : E)
    (hUnit : ‖unit‖ = 1) (hIssued : issued ≠ 0) :
    ‖issued-r • unit‖^2 = (‖issued‖-r)^2+2*r*‖issued‖*(1-cosine issued unit) := by
  have pairing : inner ℝ issued unit = cosine issued unit*‖issued‖ := by
    rw [cosine,hUnit,mul_one,div_mul_cancel₀ _ (norm_ne_zero_iff.mpr hIssued)]
  rw [norm_sub_sq_real,norm_smul,hUnit,mul_one,Real.norm_eq_abs,sq_abs,real_inner_smul_right,pairing]
  ring

private theorem issued_slope_bound (g actual ideal : E) (e : ℝ)
    (rayError : ‖actual-ideal‖ ≤ e) :
    |inner ℝ g actual - inner ℝ g ideal| ≤ ‖g‖*e := by
  rw [← inner_sub_right]
  exact (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left rayError (norm_nonneg g))

/-- Separately bounded finite/native and represented-ray errors transfer the
    matched ideal first-order gap to an interval for the observed odd contrast. -/
theorem finite_matched_gap_bound {S : Submodule ℝ E} (r : ℝ) (g p oFull oSpan : E)
    (observedFull observedSpan errFull errSpan eFull eSpan : ℝ)
    (hr : 0 ≤ r) (hg : g ≠ 0) (hp : p ≠ 0) (mem : p ∈ S)
    (orth : ∀ v ∈ S, inner ℝ (g-p) v = 0)
    (rayF : ‖oFull-ascent r g‖ ≤ eFull) (rayS : ‖oSpan-ascent r p‖ ≤ eSpan)
    (finiteF : |observedFull-inner ℝ g oFull| ≤ errFull)
    (finiteS : |observedSpan-inner ℝ g oSpan| ≤ errSpan) :
    |(observedFull-observedSpan) - r*(‖g‖-‖p‖)| ≤ errFull+errSpan+‖g‖*(eFull+eSpan) := by
  obtain ⟨_,_,_,idealF,idealS,_,_⟩ := matched_ascent_controls r g p hr hg hp mem orth
  have gapF := issued_slope_bound g oFull (ascent r g) eFull rayF
  have gapS := issued_slope_bound g oSpan (ascent r p) eSpan rayS
  rw [idealF] at gapF
  rw [idealS] at gapS
  have totalF := (abs_add_le (observedFull-inner ℝ g oFull) (inner ℝ g oFull-r*‖g‖)).trans
    (add_le_add finiteF gapF)
  have totalS := (abs_add_le (observedSpan-inner ℝ g oSpan) (inner ℝ g oSpan-r*‖p‖)).trans
    (add_le_add finiteS gapS)
  calc
    _ = |(observedFull-r*‖g‖) - (observedSpan-r*‖p‖)| := by ring_nf
    _ ≤ |observedFull-r*‖g‖| + |observedSpan-r*‖p‖| := abs_sub _ _
    _ ≤ (errFull+‖g‖*eFull)+(errSpan+‖g‖*eSpan) := by
      apply add_le_add
      · rw [show observedFull-r*‖g‖ =
            (observedFull-inner ℝ g oFull)+(inner ℝ g oFull-r*‖g‖) by ring]
        exact totalF
      · rw [show observedSpan-r*‖p‖ =
            (observedSpan-inner ℝ g oSpan)+(inner ℝ g oSpan-r*‖p‖) by ring]
        exact totalS
    _ = _ := by ring

noncomputable def hostMean (x y : E) : E := (1/2 : ℝ) • (x+y)
noncomputable def hostHalfDifference (x y : E) : E := (1/2 : ℝ) • (x-y)

/-- A shared signed ray reads exactly the mean host covector. -/
theorem shared_host_slope (gR gS v : E) :
    (inner ℝ gR v+inner ℝ gS v)/2 = inner ℝ (hostMean gR gS) v := by
  rw [hostMean,real_inner_smul_left,inner_add_left]
  ring

/-- Projecting the mean and averaging the projections agree in a fixed span. -/
theorem mean_host_projection {S : Submodule ℝ E} (gR gS pR pS : E)
    (memR : pR ∈ S) (memS : pS ∈ S)
    (orthR : ∀ v ∈ S, inner ℝ (gR-pR) v = 0)
    (orthS : ∀ v ∈ S, inner ℝ (gS-pS) v = 0) :
    hostMean pR pS ∈ S ∧ ∀ v ∈ S, inner ℝ (hostMean gR gS-hostMean pR pS) v = 0 := by
  refine ⟨S.smul_mem _ (S.add_mem memR memS), ?_⟩
  intro v hv
  rw [show hostMean gR gS-hostMean pR pS = hostMean (gR-pR) (gS-pS) by
    simp only [hostMean,smul_add,smul_sub]
    abel]
  rw [hostMean,real_inner_smul_left,inner_add_left,orthR v hv,orthS v hv,add_zero,mul_zero]

/-- Applying this to `g` and `p` bounds each shared oracle by the corresponding
    average host-specific oracle. The common radius must be nonnegative. -/
theorem shared_capacity_le_host_specific (r : ℝ) (aR aS : E) (hr : 0 ≤ r) :
    r*‖hostMean aR aS‖ ≤ (r*‖aR‖+r*‖aS‖)/2 := by
  have half : 0 ≤ (1/2 : ℝ) := by norm_num
  rw [hostMean,norm_smul,Real.norm_eq_abs,abs_of_nonneg half]
  calc
    _ ≤ r*((1/2 : ℝ)*(‖aR‖+‖aS‖)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (norm_add_le _ _) half) hr
    _ = _ := by ring

/-- Different physical host issues have an extra host-by-issue term, even
    when both were intended to instantiate one common ray. -/
theorem represented_host_average_split (gR gS oR oS : E) :
    (inner ℝ gR oR+inner ℝ gS oS)/2 =
      inner ℝ (hostMean gR gS) (hostMean oR oS) +
      inner ℝ (hostHalfDifference gR gS) (hostHalfDifference oR oS) := by
  simp only [hostMean,hostHalfDifference,real_inner_smul_left,real_inner_smul_right,
    inner_add_left,inner_add_right,inner_sub_left,inner_sub_right]
  ring

end KAM.ProjectedGradientControls

#print axioms KAM.ProjectedGradientControls.ascent_exact_radius
#print axioms KAM.ProjectedGradientControls.matched_ascent_controls
#print axioms KAM.ProjectedGradientControls.oracle_angle
#print axioms KAM.ProjectedGradientControls.oracle_distance
#print axioms KAM.ProjectedGradientControls.matched_regret_decomposition
#print axioms KAM.ProjectedGradientControls.zero_projection_sphere
#print axioms KAM.ProjectedGradientControls.realized_radius_angle_error
#print axioms KAM.ProjectedGradientControls.finite_matched_gap_bound

#print axioms KAM.ProjectedGradientControls.shared_host_slope
#print axioms KAM.ProjectedGradientControls.mean_host_projection
#print axioms KAM.ProjectedGradientControls.shared_capacity_le_host_specific
#print axioms KAM.ProjectedGradientControls.represented_host_average_split
