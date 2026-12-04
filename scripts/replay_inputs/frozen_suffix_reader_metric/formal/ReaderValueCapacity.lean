import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! Exact first-order action capacity of a fixed write subspace. -/

namespace KAM.ReaderValueCapacity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem inner_eq_projected {S : Submodule ℝ E} {g p u : E}
    (hOrthogonal : ∀ v ∈ S, inner ℝ (g - p) v = 0) (hu : u ∈ S) :
    inner ℝ g u = inner ℝ p u := by
  have h := hOrthogonal u hu
  rw [inner_sub_left] at h
  linarith

theorem first_order_upper {S : Submodule ℝ E} {g p u : E} {r : ℝ}
    (hOrthogonal : ∀ v ∈ S, inner ℝ (g - p) v = 0)
    (hu : u ∈ S) (hBudget : ‖u‖ ≤ r) :
    inner ℝ g u ≤ r * ‖p‖ := by
  rw [inner_eq_projected hOrthogonal hu]
  calc
    inner ℝ p u ≤ ‖p‖ * ‖u‖ := real_inner_le_norm p u
    _ ≤ ‖p‖ * r := mul_le_mul_of_nonneg_left hBudget (norm_nonneg p)
    _ = r * ‖p‖ := mul_comm ..

theorem first_order_attained {S : Submodule ℝ E} {g p : E} {r : ℝ}
    (hProjected : p ∈ S) (hOrthogonal : ∀ v ∈ S, inner ℝ (g - p) v = 0)
    (hBudget : 0 ≤ r) :
    ∃ u ∈ S, ‖u‖ ≤ r ∧ inner ℝ g u = r * ‖p‖ := by
  by_cases hp : p = 0
  · subst p
    exact ⟨0, S.zero_mem, by simpa, by simp⟩
  have hNorm : 0 < ‖p‖ := norm_pos_iff.mpr hp
  let u := (r / ‖p‖) • p
  have hu : u ∈ S := S.smul_mem _ hProjected
  refine ⟨u, hu, ?_, ?_⟩
  · dsimp [u]
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hBudget hNorm.le)]
    exact (div_mul_cancel₀ r hNorm.ne').le
  · calc
      inner ℝ g u = inner ℝ p u := inner_eq_projected hOrthogonal hu
      _ = (r / ‖p‖) * ‖p‖ ^ 2 := by
        dsimp [u]
        rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
      _ = r * ‖p‖ := by
        field_simp

theorem positive_gain_iff_projected_nonzero {S : Submodule ℝ E} {g p : E} {r : ℝ}
    (hProjected : p ∈ S) (hOrthogonal : ∀ v ∈ S, inner ℝ (g - p) v = 0)
    (hBudget : 0 < r) :
    (∃ u ∈ S, ‖u‖ ≤ r ∧ 0 < inner ℝ g u) ↔ p ≠ 0 := by
  constructor
  · rintro ⟨u, hu, hNorm, hGain⟩ hp
    have h := first_order_upper hOrthogonal hu hNorm
    simp [hp] at h
    linarith
  · intro hp
    obtain ⟨u, hu, hNorm, hExact⟩ := first_order_attained hProjected hOrthogonal hBudget.le
    refine ⟨u, hu, hNorm, ?_⟩
    rw [hExact]
    exact mul_pos hBudget (norm_pos_iff.mpr hp)

theorem orthogonal_capacity_decomposition {S : Submodule ℝ E} {g p : E}
    (hProjected : p ∈ S) (hOrthogonal : ∀ v ∈ S, inner ℝ (g - p) v = 0) :
    ‖g‖ ^ 2 = ‖p‖ ^ 2 + ‖g - p‖ ^ 2 := by
  have h := norm_add_sq_real (g - p) p
  rw [sub_add_cancel, hOrthogonal p hProjected, mul_zero, add_zero] at h
  linarith

theorem relative_gain_factors {S : Submodule ℝ E} {g p u : E}
    (hOrthogonal : ∀ v ∈ S, inner ℝ (g - p) v = 0)
    (hu : u ∈ S) (hp : p ≠ 0) (hg : g ≠ 0) (hu' : u ≠ 0) :
    inner ℝ g u / (‖g‖ * ‖u‖) =
      (‖p‖ / ‖g‖) * (inner ℝ p u / (‖p‖ * ‖u‖)) := by
  rw [inner_eq_projected hOrthogonal hu]
  field_simp [norm_ne_zero_iff.mpr hp, norm_ne_zero_iff.mpr hg, norm_ne_zero_iff.mpr hu']

end KAM.ReaderValueCapacity

#print axioms KAM.ReaderValueCapacity.inner_eq_projected
#print axioms KAM.ReaderValueCapacity.first_order_upper
#print axioms KAM.ReaderValueCapacity.first_order_attained
#print axioms KAM.ReaderValueCapacity.positive_gain_iff_projected_nonzero
#print axioms KAM.ReaderValueCapacity.orthogonal_capacity_decomposition
#print axioms KAM.ReaderValueCapacity.relative_gain_factors
