import Mathlib.Algebra.Module.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Span.Basic
import Mathlib.LinearAlgebra.Projection

noncomputable section
namespace Centroid
variable {V I : Type*} [AddCommGroup V] [Module ℝ V]

def rest (P : V →ₗ[ℝ] V) : V →ₗ[ℝ] V := LinearMap.id - P
def directions (μ : I → V) : Submodule ℝ V :=
  Submodule.span ℝ (Set.range (fun ij : I × I => μ ij.1 - μ ij.2))

variable (P : V →ₗ[ℝ] V) (μ : I → V)

theorem commute {J : Type*} (s : Finset J) (x : J → V) (w : J → ℝ) :
    rest P (∑ j ∈ s, w j • x j) = ∑ j ∈ s, w j • rest P (x j) := by
  simp [map_sum]

theorem restore (x : V) : rest P x + P x = x := by
  simp [rest]

theorem erase (proj : ∀ x, P (P x) = P x) (x : V) : P (rest P x) = 0 := by
  simp [rest, proj]

theorem equal_iff_fixed (x y : V) : rest P x = rest P y ↔ P (x - y) = x - y := by
  rw [← sub_eq_zero, ← map_sub]
  change (x - y) - P (x - y) = 0 ↔ _
  rw [sub_eq_zero, eq_comm]

theorem minimal (h : ∀ i j, rest P (μ i) = rest P (μ j)) :
    directions μ ≤ LinearMap.range P := by
  apply Submodule.span_le.mpr
  rintro _ ⟨⟨i,j⟩, rfl⟩
  exact ⟨μ i - μ j, (equal_iff_fixed P _ _).mp (h i j)⟩

theorem characterize (proj : ∀ x, P (P x) = P x) :
    (∀ i j, rest P (μ i) = rest P (μ j)) ↔ directions μ ≤ LinearMap.range P := by
  refine ⟨minimal P μ, ?_⟩
  intro h i j
  apply (equal_iff_fixed P _ _).mpr
  have hd : μ i - μ j ∈ directions μ := Submodule.subset_span ⟨(i,j),rfl⟩
  obtain ⟨x, hx⟩ := h hd
  rw [← hx, proj]

theorem affine (h : ∀ i j, P (μ i - μ j) = μ i - μ j)
    (f : V →ₗ[ℝ] ℝ) (b : ℝ) (i j : I) :
    f (rest P (μ i)) + b = f (rest P (μ j)) + b := by
  rw [(equal_iff_fixed P _ _).mpr (h i j)]

theorem centered_span (s : Finset I) (w : I → ℝ)
    (normalized : ∑ i ∈ s, w i = 1) (centered : ∑ i ∈ s, w i • μ i = 0) :
    directions μ = Submodule.span ℝ (Set.range μ) := by
  apply le_antisymm
  · apply Submodule.span_le.mpr
    rintro _ ⟨⟨i,j⟩, rfl⟩
    exact Submodule.sub_mem _ (Submodule.subset_span ⟨i, rfl⟩)
      (Submodule.subset_span ⟨j, rfl⟩)
  · apply Submodule.span_le.mpr
    rintro _ ⟨i, rfl⟩
    have h : ∑ j ∈ s, w j • (μ i - μ j) ∈ directions μ := by
      apply Submodule.sum_mem
      exact fun j _ => Submodule.smul_mem _ _ (Submodule.subset_span ⟨(i,j), rfl⟩)
    simpa only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, normalized, one_smul,
      centered, sub_zero] using h

end Centroid
end

#print axioms Centroid.commute
#print axioms Centroid.restore
#print axioms Centroid.erase
#print axioms Centroid.equal_iff_fixed
#print axioms Centroid.minimal
#print axioms Centroid.characterize
#print axioms Centroid.affine
#print axioms Centroid.centered_span
