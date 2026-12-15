import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Growth
noncomputable def first (a x y b : ℝ) := ((a-x)+(y-b))/2
noncomputable def second (a x y b : ℝ) := ((a-y)+(x-b))/2
theorem total (a x y b : ℝ) : first a x y b + second a x y b = a-b := by
  unfold first second
  ring
theorem difference (a x y b : ℝ) : first a x y b - second a x y b = y-x := by
  unfold first second
  ring
theorem trajectory (a x y b c u v d : ℝ) :
    (first c u v d - first a x y b) - (second c u v d - second a x y b) =
    (v-u)-(y-x) := by
  linarith [difference a x y b, difference c u v d]
theorem dominates (a x y b c u v d : ℝ) :
    first c u v d - first a x y b > second c u v d - second a x y b ↔
    v-u > y-x := by
  constructor <;> intro h <;> linarith [trajectory a x y b c u v d]
end Growth
#print axioms Growth.total
#print axioms Growth.difference
#print axioms Growth.trajectory
#print axioms Growth.dominates
