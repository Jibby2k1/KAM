import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
namespace Spline
open Real
noncomputable def gap (u b k l p r x : ℝ) := ((u*x+b)*k-p)-((u*x+b)*l-r)
noncomputable def bend (x : ℝ) := -x + 2*max x 0 - 1/2

theorem midpoint (u b k l p r : ℝ) :
    gap u b k l p r (-1) + gap u b k l p r 1 = 2 * gap u b k l p r 0 := by
  unfold gap
  ring

theorem noThree (u b k l p r : ℝ)
    (h : 0 < gap u b k l p r (-1)) (j : 0 < gap u b k l p r 1) :
    0 < gap u b k l p r 0 := by
  linarith [midpoint u b k l p r]

theorem affineTwo : 0 < gap 1 (-1/2) 1 (-1) 0 0 1 ∧
    gap 1 (-1/2) 1 (-1) 0 0 0 < 0 := by
  norm_num [gap]

theorem hingeMargin : 2*bend (-1) = 1 ∧ 2*bend 0 = -1 ∧ 2*bend 1 = 1 := by
  norm_num [bend, max_def]

theorem stable (x : ℝ) (h : x ≤ -(3/4) ∨ 3/4 ≤ x) :
    (1:ℝ)/2 ≤ 2*bend x := by
  unfold bend
  rcases h with h | h
  · rw [max_eq_right (by linarith : x ≤ 0)]
    linarith
  · rw [max_eq_left (by linarith : 0 ≤ x)]
    linarith

theorem central (x : ℝ) (l : -(1/4) ≤ x) (r : x ≤ 1/4) :
    2*bend x ≤ -(1/2) := by
  unfold bend
  rcases le_total x 0 with h | h
  · rw [max_eq_right h]
    linarith
  · rw [max_eq_left h]
    linarith

theorem monotoneScore (f : ℝ → ℝ) (hf : StrictMono f) (a b : ℝ) :
    f a < f b ↔ a < b := hf.lt_iff_lt

theorem partSum (a b c d : ℝ) (h : a+c > 0) (g : b+d > 0) :
    a+d > 0 ∨ b+c > 0 := by
  by_cases k : a+d > 0
  · exact Or.inl k
  · exact Or.inr (by linarith)

theorem duplicateExpert (p a : ℝ) : p*a+(1-p)*a = a := by ring
#print axioms midpoint
#print axioms noThree
#print axioms affineTwo
#print axioms hingeMargin
#print axioms stable
#print axioms central
#print axioms monotoneScore
#print axioms partSum
#print axioms duplicateExpert
end Spline
