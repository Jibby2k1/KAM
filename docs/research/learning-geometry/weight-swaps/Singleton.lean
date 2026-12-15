import Mathlib.Analysis.SpecialFunctions.Exp
namespace SingletonKey
open Real
theorem oneKey (s v : ℝ) : exp s / exp s * v = v := by
  rw [div_self (exp_pos s).ne', one_mul]
theorem noEffect (a b v : ℝ) :
    exp a / exp a * v - exp b / exp b * v = 0 := by
  rw [oneKey, oneKey, sub_self]
end SingletonKey
#print axioms SingletonKey.oneKey
#print axioms SingletonKey.noEffect
