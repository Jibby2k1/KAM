import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Triangle
-- Pair margins around the loop A to B, B to C, C to A.
theorem coherent (x y z : ℝ) : (x-y)+(y-z)+(z-x)=0 := by ring
theorem reconstruct (a b c : ℝ) (h : a+b+c=0) :
    ∃ x y z : ℝ, a=x-y ∧ b=y-z ∧ c=z-x := by
  exact ⟨a+b,b,0,by ring,by ring,by linarith⟩
theorem residual (a b c : ℝ) :
    a - ((a-c)/3 - (b-a)/3) = (a+b+c)/3 := by ring
theorem pythagoras (a b c x y z : ℝ) :
    (a-(x-y))^2 + (b-(y-z))^2 + (c-(z-x))^2 =
    (a+b+c)^2/3 +
    (a-(a+b+c)/3-(x-y))^2 + (b-(a+b+c)/3-(y-z))^2 +
    (c-(a+b+c)/3-(z-x))^2 := by ring
theorem optimum (a b c x y z : ℝ) :
    (a+b+c)^2/3 ≤ (a-(x-y))^2 + (b-(y-z))^2 + (c-(z-x))^2 := by
  rw [pythagoras]
  linarith only [sq_nonneg (a-(a+b+c)/3-(x-y)), sq_nonneg (b-(a+b+c)/3-(y-z)),
    sq_nonneg (c-(a+b+c)/3-(z-x))]
#print axioms coherent
#print axioms reconstruct
#print axioms residual
#print axioms pythagoras
#print axioms optimum
end Triangle
