import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
namespace Mixed
theorem midpoint (p q y d e : ℝ) :
    (p-y)*d+(q-y)*e = (p-q)*(d-e)/2+((p+q)/2-y)*(d+e) := by ring

theorem additive (p q y d : ℝ) :
    (p-y)*d+(q-y)*(-d) = (p-q)*d := by ring

theorem rectangle (a b c d : ℝ) :
    ((a+d)-(a+c))+((b+c)-(b+d)) = 0 := by ring
end Mixed
#print axioms Mixed.midpoint
#print axioms Mixed.additive
#print axioms Mixed.rectangle
