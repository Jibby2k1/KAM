import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Scale
noncomputable def credit (a b x y : ℝ) := (b-a)*(x+y)/2
theorem move (a x t : ℝ) (ht : 0 < t) : (a/t)*|t*x| = a*|x| := by
  rw [abs_mul,abs_of_pos ht,← mul_assoc,div_mul_cancel₀ _ ht.ne']
theorem assign (x y s : ℝ) :
    credit 1 s x x = s*x-x ∧ credit 1 1 y (s*y) = 0 := by
  unfold credit
  constructor <;> ring
noncomputable def part (a b x y u v : ℝ) :=
  (b-a)*(2*x*u + y*u + x*v + 2*y*v)/6
theorem three (a b x y u v : ℝ) :
    b*y*v - a*x*u = part a b x y u v + part x y a b u v + part u v a b x y := by
  unfold part
  ring
theorem zero (a x y u v : ℝ) : part a a x y u v = 0 := by
  unfold part
  ring
end Scale
#print axioms Scale.move
#print axioms Scale.assign
#print axioms Scale.three
#print axioms Scale.zero
