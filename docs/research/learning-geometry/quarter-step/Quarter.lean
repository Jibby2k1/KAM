import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Quarter
theorem swap (a b x y : ℝ) :
    (|a*(-y)+b*x|, |b*(-y)-a*x|) = (|b*x-a*y|, |a*x+b*y|) := by
  rw [show a*(-y)+b*x=b*x-a*y by ring,
      show b*(-y)-a*x= -(a*x+b*y) by ring, abs_neg]
theorem split (p q x y m c : ℝ) :
    p*x+q*y-c = ((p+q)*m-c) + (p+q)*((x+y)/2-m) + (p-q)*((x-y)/2) := by ring
theorem unique (f g r u v : ℝ) (hf : f = r+u+v) (hg : g = r+u-v) :
    u = (f+g)/2-r ∧ v = (f-g)/2 := by
  rw [hf,hg]
  constructor <;> ring
theorem pairedEnergy (u v : ℝ) :
    ((u+v)^2 + (u-v)^2)/2 = u^2+v^2 := by ring
end Quarter
#print axioms Quarter.swap
#print axioms Quarter.split
#print axioms Quarter.unique
#print axioms Quarter.pairedEnergy
