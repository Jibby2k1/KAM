import Mathlib.Analysis.InnerProductSpace.LinearMap

open scoped BigOperators RealInnerProductSpace

namespace SourceGeometry

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

noncomputable def cosine (epsilon : ℝ) (v h : E) : ℝ :=
  inner ℝ v h / (max ‖v‖ epsilon * max ‖h‖ epsilon)

noncomputable def prefixMean {ι : Type*} (s : Finset ι) (x : ι → E) : E :=
  (1 / (s.card : ℝ)) • ∑ i ∈ s, x i

/-- The mean embedding of a fixed prefix commutes with orthogonal changes
of coordinates, including on empty prefixes. -/
theorem prefixMean_map {ι : Type*} (A : E ≃ₗᵢ[ℝ] F) (s : Finset ι) (x : ι → E) :
    prefixMean s (A ∘ x) = A (prefixMean s x) := by
  unfold prefixMean
  rw [A.map_smul, map_sum]
  rfl

/-- Every individual value-to-source cosine is unchanged under a common
orthogonal coordinate change, including the epsilon-stabilized denominator. -/
theorem cosine_prefix_map {ι : Type*} (A : E ≃ₗᵢ[ℝ] F) (s : Finset ι)
    (x : ι → E) (v : E) (epsilon : ℝ) :
    cosine epsilon (A v) (prefixMean s (A ∘ x)) =
      cosine epsilon v (prefixMean s x) := by
  rw [prefixMean_map, cosine, cosine, A.norm_map, A.norm_map, A.inner_map_map]

end SourceGeometry

#print axioms SourceGeometry.prefixMean_map
#print axioms SourceGeometry.cosine_prefix_map
