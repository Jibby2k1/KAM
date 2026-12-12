import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
open Finset
namespace Radius
variable {ι : Type} [Fintype ι]

theorem crossed (cc ca ac aa : ℝ) :
    aa - cc = ((ac - cc) + (aa - ca))/2 + ((ca - cc) + (aa - ac))/2 := by ring

theorem evenCancellation (a b : ℝ) : (a + b + (a - b))/2 = a := by ring

/-- z and w are logit vectors and u and v their log partition values.
The algebra applies for arbitrary offsets and normalized weights. -/
theorem relative (p z w : ι → ℝ) (u v : ℝ) (mass : ∑ i, p i = 1) :
    (∑ i, p i * ((z i - u) - (w i - v))) =
      v - u - ∑ i, p i * (w i - z i) := by
  have h (i : ι) : p i * ((z i - u) - (w i - v)) =
      p i * (v - u) - p i * (w i - z i) := by ring
  simp_rw [h]
  rw [sum_sub_distrib, ← sum_mul, mass, one_mul]

theorem lossChange (p z w : ι → ℝ) (u v : ℝ) (y : ι) (mass : ∑ i, p i = 1) :
    (v - w y) - (u - z y) =
    (∑ i, p i * ((z i - u) - (w i - v))) +
      ((∑ i, p i * (w i - z i)) - (w y - z y)) := by
  rw [relative p z w u v mass]
  ring

theorem stationaryResidual (a b c : ℝ) :
    ((a+b) + (a+c))/2 - a = (b+c)/2 := by ring
end Radius
#print axioms Radius.crossed
#print axioms Radius.evenCancellation
#print axioms Radius.relative
#print axioms Radius.lossChange
#print axioms Radius.stationaryResidual
