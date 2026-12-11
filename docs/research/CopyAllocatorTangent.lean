import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace CopyAllocatorTangent

open BigOperators

/-- The bounded exponential score change has zero displacement at initialization
and derivative four times the score direction times the bound. The fraction is
the exponential formula for tanh at four times the scaled score. -/
theorem bounded_excess (bound x : ℝ) :
    HasDerivAt
      (fun t : ℝ => Real.exp (bound * ((Real.exp (8 * t * x) - 1) /
        (Real.exp (8 * t * x) + 1))) - 1)
      (4 * bound * x) 0 := by
  have h₀ : HasDerivAt (fun t : ℝ => 8 * t * x) (8 * x) 0 := by
    convert (((hasDerivAt_id (0 : ℝ)).const_mul 8).mul_const x) using 1
    ring
  have h₁ := (Real.hasDerivAt_exp (8 * (0 : ℝ) * x)).comp 0 h₀
  have h₂ : HasDerivAt
      (fun t : ℝ => (Real.exp (8 * t * x) - 1)/(Real.exp (8 * t * x) + 1))
      (4 * x) 0 := by
    have h := (h₁.sub_const 1).div (h₁.add_const 1) (by simp)
    convert h using 1
    simp
    ring
  have h₃ := (Real.hasDerivAt_exp
    (bound * ((Real.exp (8 * (0 : ℝ) * x) - 1)/(Real.exp (8 * (0 : ℝ) * x) + 1)))).comp 0
    (h₂.const_mul bound)
  convert h₃.sub_const 1 using 1
  simp
  ring

/-- For a zero-initialized copy tilt, only the class derivative minus
the query-average derivative survives the quotient rule. -/
theorem normalized_reallocation (g c : ℝ → ℝ) (dg dc w : ℝ)
    (hg : HasDerivAt g dg 0) (hc : HasDerivAt c dc 0)
    (gzero : g 0 = 0) (czero : c 0 = 0) :
    HasDerivAt (fun t => w * ((g t - c t) / (1 + c t))) (w * (dg-dc)) 0 := by
  have h := ((hg.sub hc).div (hc.const_add 1) (by simp [czero])).const_mul w
  simpa [gzero, czero] using h

/-- Weighted query centering conserves the total copy mass to first order. -/
theorem centered_mass {I : Type*} (s : Finset I) (weight direction : I → ℝ)
    (positive : (∑ i ∈ s, weight i) ≠ 0) :
    ∑ i ∈ s, weight i *
        (direction i - (∑ j ∈ s, weight j * direction j)/(∑ j ∈ s, weight j)) = 0 := by
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  field_simp
  ring

end CopyAllocatorTangent

#print axioms CopyAllocatorTangent.bounded_excess
#print axioms CopyAllocatorTangent.normalized_reallocation
#print axioms CopyAllocatorTangent.centered_mass
