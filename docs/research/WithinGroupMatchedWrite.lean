import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.LinearAlgebra.LinearIndependent.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
## Mass-preserving matched writes

Two independent image directions in the common kernel of the total-mass
and evidence-mass maps can supply a nonzero control write orthogonal to
any given write. Positive norm matching follows by rescaling. A separate
coordinate condition gives a sufficient radius for retaining positivity.

The results concern exact real arithmetic with a fixed linear write map.
They do not assert that a positive radius is large enough for a given
experiment, or that a rounded intervention remains exactly matched.
-/

namespace KAM.WithinGroupMatchedWrite

open scoped RealInnerProductSpace

variable {V E : Type*} [AddCommGroup V] [Module ℝ V]
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def MassNeutral (total evidence : V →ₗ[ℝ] ℝ) (v : V) : Prop :=
  total v = 0 ∧ evidence v = 0

/-- The image of a mass-neutral direction can be nonzero and orthogonal to
the specified reference whenever the neutral image contains an independent pair. -/
theorem exists_orthogonal_write (total evidence : V →ₗ[ℝ] ℝ)
    (write : V →ₗ[ℝ] E) (reference : E) (u v : V)
    (hu : MassNeutral total evidence u) (hv : MassNeutral total evidence v)
    (independent : LinearIndependent ℝ ![write u, write v]) :
    ∃ h, MassNeutral total evidence h ∧ write h ≠ 0 ∧ ⟪write h, reference⟫ = 0 := by
  have pair : write v ≠ 0 ∧ ∀ c : ℝ, c • write v ≠ write u := by
    simpa using (linearIndependent_fin2.mp independent)
  let a := ⟪write u, reference⟫
  let b := ⟪write v, reference⟫
  by_cases both : a = 0 ∧ b = 0
  · have nonzero : write u ≠ 0 := by
      intro zero
      exact pair.2 0 (by simp [zero])
    exact ⟨u, hu, nonzero, both.1⟩
  · let h := b • u - a • v
    have mass : MassNeutral total evidence h := by
      simp [MassNeutral, h, hu.1, hu.2, hv.1, hv.2]
    have nonzero : write h ≠ 0 := by
      intro zero
      have relation : b • write u = a • write v := by
        apply sub_eq_zero.mp
        simpa only [h, map_sub, map_smul] using zero
      by_cases hb : b = 0
      · have ha : a ≠ 0 := fun ha => both ⟨ha, hb⟩
        have vanished : a • write v = 0 := by simpa [hb] using relation.symm
        exact pair.1 ((smul_eq_zero.mp vanished).resolve_left ha)
      · apply pair.2 (b⁻¹ * a)
        calc
          (b⁻¹ * a) • write v = b⁻¹ • (a • write v) := by rw [mul_smul]
          _ = b⁻¹ • (b • write u) := by rw [← relation]
          _ = write u := by rw [← mul_smul, inv_mul_cancel₀ hb, one_smul]
    have orthogonal : ⟪write h, reference⟫ = 0 := by
      simp only [h, map_sub, map_smul, inner_sub_left, real_inner_smul_left]
      change b * a - a * b = 0
      ring
    exact ⟨h, mass, nonzero, orthogonal⟩

/-- The resulting direction can match any nonnegative write norm. Its write
is nonzero for a positive target norm. -/
theorem exists_norm_matched_orthogonal_write (total evidence : V →ₗ[ℝ] ℝ)
    (write : V →ₗ[ℝ] E) (reference : E) (u v : V)
    (hu : MassNeutral total evidence u) (hv : MassNeutral total evidence v)
    (independent : LinearIndependent ℝ ![write u, write v])
    (dose : ℝ) (dose_nonnegative : 0 ≤ dose) :
    ∃ h, MassNeutral total evidence h ∧ ⟪write h, reference⟫ = 0 ∧ ‖write h‖ = dose := by
  obtain ⟨h, mass, nonzero, orthogonal⟩ :=
    exists_orthogonal_write total evidence write reference u v hu hv independent
  let scale := dose / ‖write h‖
  have hscale : 0 ≤ scale := div_nonneg dose_nonnegative (norm_nonneg _)
  refine ⟨scale • h, ?_, ?_, ?_⟩
  · simp [MassNeutral, mass.1, mass.2]
  · simp [real_inner_smul_left, orthogonal]
  · rw [map_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hscale]
    exact div_mul_cancel₀ dose (norm_ne_zero_iff.mpr nonzero)

/-- A scalar radius with strict coordinate room permits both signs of a
probability perturbation. Coordinates are measured before native rounding. -/
theorem positive_within_coordinate_radius {I : Type*} (q h : I → ℝ) (r : ℝ)
    (nonnegative : 0 ≤ r) (room : ∀ i, r * |h i| < q i) :
    ∀ i, 0 < q i + r * h i ∧ 0 < q i - r * h i := by
  intro i
  have lower : -(r * |h i|) ≤ r * h i := by
    rw [← mul_neg]
    exact mul_le_mul_of_nonneg_left (neg_abs_le (h i)) nonnegative
  have upper := mul_le_mul_of_nonneg_left (le_abs_self (h i)) nonnegative
  have margin := room i
  constructor <;> linarith

/-- A desired write norm up to radius times the available directional gain
keeps every coordinate positive after the corresponding rescaling. -/
theorem positive_within_write_radius {I : Type*} (q h : I → ℝ) (radius dose gain : ℝ)
    (dose_nonnegative : 0 ≤ dose) (gain_positive : 0 < gain)
    (room : ∀ i, radius * |h i| < q i) (small : dose ≤ radius * gain) :
    ∀ i, 0 < q i + dose / gain * h i ∧ 0 < q i - dose / gain * h i := by
  apply positive_within_coordinate_radius q h (dose / gain) (div_nonneg dose_nonnegative gain_positive.le)
  intro i
  exact (mul_le_mul_of_nonneg_right ((div_le_iff₀ gain_positive).mpr small) (abs_nonneg _)).trans_lt
    (room i)

#print axioms exists_orthogonal_write
#print axioms exists_norm_matched_orthogonal_write
#print axioms positive_within_coordinate_radius
#print axioms positive_within_write_radius

end KAM.WithinGroupMatchedWrite
