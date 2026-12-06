import Mathlib.Analysis.InnerProductSpace.Orthonormal
import Mathlib.Tactic.Ring

open scoped BigOperators RealInnerProductSpace

namespace HistogramGeometry

variable {ι E : Type*} [Fintype ι] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def pooled (e : ι → E) (hist : ι → ℝ) : E :=
  ∑ k, hist k • e k

/-- With an orthonormal token dictionary, the pooled Gram matrix is exactly
the ordinary Gram matrix of raw token histograms. -/
theorem histogram_inner (e : ι → E) (h : Orthonormal ℝ e) (x y : ι → ℝ) :
    inner ℝ (pooled e x) (pooled e y) = ∑ k, x k * y k := by
  simpa [pooled] using h.inner_sum x y Finset.univ

theorem histogram_norm (e : ι → E) (h : Orthonormal ℝ e) (x : ι → ℝ) :
    ‖pooled e x‖ ^ 2 = ∑ k, x k ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, histogram_inner e h]
  simp [pow_two]

end HistogramGeometry

#print axioms HistogramGeometry.histogram_inner
#print axioms HistogramGeometry.histogram_norm
