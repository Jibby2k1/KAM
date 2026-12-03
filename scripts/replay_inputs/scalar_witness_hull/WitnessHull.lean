import Mathlib.Analysis.Convex.Hull
import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Tactic.Linarith

/-! An exact limit on single-direction certificates for writes. -/

namespace KAM.WitnessHull

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A uniform scalar lower gap persists throughout the closed convex hull. -/
theorem uniform_witness_gap_extends (reachable : Set E) (target witness : E) (gap : ℝ)
    (hgap : ∀ w ∈ reachable, gap ≤ ⟪witness, target - w⟫_ℝ) :
    ∀ w ∈ closure (convexHull ℝ reachable), gap ≤ ⟪witness, target - w⟫_ℝ := by
  let half := {w : E | ⟪witness, w⟫_ℝ ≤ ⟪witness, target⟫_ℝ - gap}
  have hconvex : Convex ℝ half := convex_halfSpace_le (innerₛₗ ℝ witness).isLinear _
  have hclosed : IsClosed half := isClosed_le (continuous_const.inner continuous_id) continuous_const
  have hsub : reachable ⊆ half := by
    intro w hw
    have h := hgap w hw
    rw [inner_sub_right] at h
    change ⟪witness, w⟫_ℝ ≤ ⟪witness, target⟫_ℝ - gap
    linarith only [h]
  intro w hw
  have hw' := closure_minimal (convexHull_min hsub hconvex) hclosed hw
  change ⟪witness, w⟫_ℝ ≤ ⟪witness, target⟫_ℝ - gap at hw'
  rw [inner_sub_right]
  linarith only [hw']

/-- The closed convex hull bounds the gap certified by any norm-bounded
linear witness. -/
theorem unit_witness_gap_le_hull_distance (reachable : Set E) (target witness : E)
    {gap : ℝ} (hne : reachable.Nonempty) (hnorm : ‖witness‖ ≤ 1)
    (hgap : ∀ w ∈ reachable, gap ≤ ⟪witness, target - w⟫_ℝ) :
    gap ≤ Metric.infDist target (closure (convexHull ℝ reachable)) := by
  have hne' : (closure (convexHull ℝ reachable)).Nonempty :=
    hne.mono ((subset_convexHull ℝ reachable).trans subset_closure)
  apply (Metric.le_infDist hne').mpr
  intro w hw
  rw [dist_eq_norm]
  calc
    gap ≤ ⟪witness, target - w⟫_ℝ := uniform_witness_gap_extends reachable target witness gap hgap w hw
    _ ≤ |⟪witness, target - w⟫_ℝ| := le_abs_self _
    _ ≤ ‖witness‖ * ‖target - w‖ := abs_real_inner_le_norm _ _
    _ ≤ 1 * ‖target - w‖ := mul_le_mul_of_nonneg_right hnorm (norm_nonneg _)
    _ = ‖target - w‖ := one_mul _

/-- Projection onto the closed convex hull attains the exact best
norm-bounded linear witness gap. -/
theorem witness_achieves_hull_distance [CompleteSpace E] (reachable : Set E) (target : E)
    (hne : reachable.Nonempty) :
    ∃ witness : E, ‖witness‖ ≤ 1 ∧
      ∀ w ∈ reachable, Metric.infDist target (closure (convexHull ℝ reachable)) ≤ ⟪witness, target - w⟫_ℝ := by
  let hull := closure (convexHull ℝ reachable)
  have hsubset : reachable ⊆ hull := (subset_convexHull ℝ reachable).trans subset_closure
  have hc : Convex ℝ hull := (convex_convexHull ℝ reachable).closure
  obtain ⟨v, hv, hproj⟩ := exists_norm_eq_iInf_of_complete_convex
    (hne.mono hsubset) isClosed_closure.isComplete hc target
  have hd : Metric.infDist target hull = ‖target - v‖ := by
    rw [Metric.infDist_eq_iInf, hproj]
    simp only [dist_eq_norm]
  by_cases hz : ‖target - v‖ = 0
  · refine ⟨0, by simp, ?_⟩
    intro w _
    change Metric.infDist target hull ≤ ⟪(0 : E), target - w⟫_ℝ
    simp [hd, hz]
  have positive : 0 < ‖target - v‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hz)
  let witness := ‖target - v‖⁻¹ • (target - v)
  have hnorm : ‖witness‖ = 1 := by
    simp [witness, norm_smul, hz]
  refine ⟨witness, le_of_eq hnorm, ?_⟩
  intro w hw
  change Metric.infDist target hull ≤ ⟪witness, target - w⟫_ℝ
  have hnonpos := (norm_eq_iInf_iff_real_inner_le_zero hc hv).mp hproj w (hsubset hw)
  rw [hd]
  calc
    ‖target - v‖ = ‖target - v‖⁻¹ * ‖target - v‖ ^ 2 := by
      rw [pow_two, ← mul_assoc, inv_mul_cancel₀ hz, one_mul]
    _ ≤ ‖target - v‖⁻¹ * (‖target - v‖ ^ 2 - ⟪target - v, w - v⟫_ℝ) :=
      mul_le_mul_of_nonneg_left (by linarith only [hnonpos]) (inv_nonneg.mpr positive.le)
    _ = ⟪witness, target - w⟫_ℝ := by
      change _ = ⟪‖target - v‖⁻¹ • (target - v), target - w⟫_ℝ
      rw [real_inner_smul_left, ← real_inner_self_eq_norm_sq,
        ← inner_sub_right, sub_sub_sub_cancel_right]

/-- A linear witness with a uniform strict tolerance margin exists exactly
when the closed convex hull lies farther away than that tolerance. -/
theorem uniform_linear_exclusion_iff_hull_distance [CompleteSpace E] (reachable : Set E)
    (target : E) (tol : ℝ) (hne : reachable.Nonempty) :
    (∃ witness : E, ‖witness‖ ≤ 1 ∧ ∃ gap : ℝ, tol < gap ∧
      ∀ w ∈ reachable, gap ≤ ⟪witness, target - w⟫_ℝ) ↔
      tol < Metric.infDist target (closure (convexHull ℝ reachable)) := by
  constructor
  · rintro ⟨witness, hn, gap, htol, hg⟩
    exact htol.trans_le (unit_witness_gap_le_hull_distance reachable target witness hne hn hg)
  · intro htol
    obtain ⟨witness, hn, hg⟩ := witness_achieves_hull_distance reachable target hne
    exact ⟨witness, hn, _, htol, hg⟩

/-- A point in the closed convex hull can have a genuine joint gap while
every linear witness lacks any uniformly positive gap. -/
theorem hull_membership_precludes_positive_linear_gap (reachable : Set E) (target witness : E)
    (hull : target ∈ closure (convexHull ℝ reachable)) {gap : ℝ}
    (hgap : ∀ w ∈ reachable, gap ≤ ⟪witness, target - w⟫_ℝ) :
    gap ≤ 0 := by
  simpa only [sub_self, inner_zero_right] using
    uniform_witness_gap_extends reachable target witness gap hgap target hull

/-- The antipodal fixed-key constraint also gives the sharp same 1/2
distance in Euclidean coordinates.  The write (1/2,0) attains it. -/
theorem antipodal_identity_implies_euclidean_gap {s b : ℝ}
    (hinvariant : 0 ≤ 2 * s - 1 + b ^ 2) :
    (1 / 4 : ℝ) ≤ s ^ 2 + b ^ 2 := by
  by_cases h : 1 / 2 ≤ s
  · nlinarith only [sq_nonneg b, mul_nonneg (sub_nonneg.mpr h) (show 0 ≤ s + 1 / 2 by linarith)]
  · have h' : s ≤ 1 / 2 := le_of_not_ge h
    nlinarith only [hinvariant,
      mul_nonneg (sub_nonneg.mpr h') (show 0 ≤ 3 / 2 - s by linarith)]

end KAM.WitnessHull
