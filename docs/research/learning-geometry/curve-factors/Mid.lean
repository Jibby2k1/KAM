import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Mid
theorem split (c d x y : ℝ) : d*y-c*x = (d-c)*((x+y)/2) + ((c+d)/2)*(y-x) := by ring
theorem readout (c d x y : ℝ) :
    (d-c)*((x+y)/2) = ((d*x-c*x)+(d*y-c*y))/2 := by ring
theorem feature (c d x y : ℝ) :
    ((c+d)/2)*(y-x) = ((c*y-c*x)+(d*y-d*x))/2 := by ring
theorem partition (a b t : ℝ) (h : t=a+b) : a*t+b*t=t^2 := by rw [h];ring
theorem dominant (a b : ℝ) : a*(a+b)-b*(a+b)=a^2-b^2 := by ring
theorem norm (c x s : ℝ) (hs : 0<s) : (c*s)*|x/s| = c*|x| := by
  rw [abs_div, abs_of_pos hs, mul_assoc, mul_div_cancel₀ _ hs.ne']
end Mid
#print axioms Mid.split
#print axioms Mid.readout
#print axioms Mid.feature
#print axioms Mid.partition
#print axioms Mid.dominant
#print axioms Mid.norm
