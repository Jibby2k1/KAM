import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Match
variable (a b u v : ℝ)
theorem tied :
    (u*a+v*b + (v*a+u*b))/2 = ((u+v)/2)*a + ((u+v)/2)*b := by ring
theorem contrast :
    (u*a+v*b) - (v*a+u*b) = (u-v)*(a-b) := by ring
theorem center (m n : ℝ) :
    u*(a-m)+v*(b-n)-(v*(a-m)+u*(b-n)) =
    (u-v)*(a-b) - (u-v)*(m-n) := by ring
noncomputable def distance (z : ℝ) := 2 - 2*z^2
theorem assign : distance a + distance b ≤ distance u + distance v ↔
    u^2+v^2 ≤ a^2+b^2 := by
  unfold distance
  constructor <;> intro h <;> linarith
theorem projector (x y r s : ℝ) (q : x^2+y^2=1) (p : r^2+s^2=1) :
    (x*x-r*r)^2 + 2*(x*y-r*s)^2 + (y*y-s*s)^2 = distance (x*r+y*s) := by
  unfold distance
  calc
    _ = (x^2+y^2)^2+(r^2+s^2)^2-2*(x*r+y*s)^2 := by ring
    _ = _ := by rw [q,p];ring
end Match
#print axioms Match.tied
#print axioms Match.contrast
#print axioms Match.center
#print axioms Match.assign
#print axioms Match.projector
