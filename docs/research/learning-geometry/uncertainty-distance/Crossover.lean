import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
open Real
namespace Crossover
theorem selfOnly (a b : ℝ) :
    ((b-a)+(b-a)+(a-b)+(a-b))/4 = 0 := by ring
theorem fixedMarginal (x y : ℝ) :
    (x+x+y+y+x+y+x+y)/8 = (x+y+x+y+x+x+y+y)/8 := by ring
theorem binaryFloor (p q : ℝ) (hp : 0 < p) (hq : 0 < q) (h : p + q ≤ 1) :
    log 2 ≤ (-log p - log q)/2 := by
  have a := Real.log_le_sub_one_of_pos (show 0 < 2*p by linarith)
  have b := Real.log_le_sub_one_of_pos (show 0 < 2*q by linarith)
  rw [Real.log_mul (by norm_num : (2:ℝ) ≠ 0) hp.ne'] at a
  rw [Real.log_mul (by norm_num : (2:ℝ) ≠ 0) hq.ne'] at b
  linarith
theorem separateMass (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    (-log p - log q)/2 = -log (p+q) + (-log (p/(p+q)) - log (q/(p+q)))/2 := by
  rw [Real.log_div hp.ne' (add_pos hp hq).ne', Real.log_div hq.ne' (add_pos hp hq).ne']
  ring
#print axioms selfOnly
#print axioms fixedMarginal
#print axioms binaryFloor
#print axioms separateMass
end Crossover
