import Mathlib.Tactic.Ring
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
namespace Residual
open Finset
variable {ι : Type} [Fintype ι]
theorem mass (q : ι → ℝ) (s : ℝ) (h : ∑ i, q i = 1) :
    s + ∑ i, (1-s)*q i = 1 := by
  rw [← mul_sum,h];ring
theorem target (s : ℝ) : s-1 = (1-s)*(-1) := by ring
theorem split (s t p q : ℝ) :
    (1-s)*p - (1-t)*q = (t-s)*((p+q)/2) + (1-(s+t)/2)*(p-q) := by ring
theorem mixed (s t p q : ℝ) :
    (1-s)*p - (1-t)*p - (1-s)*q + (1-t)*q = (t-s)*(p-q) := by ring
end Residual
#print axioms Residual.mass
#print axioms Residual.target
#print axioms Residual.split
#print axioms Residual.mixed
