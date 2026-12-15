import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Cross
theorem energy (a b c d : ℝ) :
    (a^2+b^2+c^2+d^2)/4 =
    ((a+b+c+d)/4)^2 + ((a+b-c-d)/4)^2 +
    ((a-b+c-d)/4)^2 + ((a-b-c+d)/4)^2 := by ring
end Cross
#print axioms Cross.energy

namespace Cross
theorem agreement (a b c d : ℝ) :
    2 * (a*b + c*d) =
    8 * (((a+b+c+d)/4)^2 + ((a+b-c-d)/4)^2) - (a^2+b^2+c^2+d^2) := by ring
theorem deficit (a b c d : ℝ) :
    a^2+b^2+c^2+d^2 - 2 * (a*b + c*d) = (a-b)^2+(c-d)^2 := by ring
end Cross
#print axioms Cross.agreement
#print axioms Cross.deficit
