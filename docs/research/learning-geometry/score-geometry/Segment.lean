import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Segment
-- All statements below assume the loss chord inequality at the selected t.
theorem savings (baseline ordinary corrected middle t : ℝ)
    (chord : middle ≤ (1-t)*ordinary + t*corrected) :
    (1-t)*(baseline-ordinary)+t*(baseline-corrected) ≤ baseline-middle := by
  linarith
theorem retention (a b gain low excess t : ℝ)
    (aBound : low ≤ a) (bBound : excess ≤ b-3/4*a)
    (h : 0 ≤ t) (h' : t ≤ 1)
    (chord : (1-t)*a+t*b ≤ gain) :
    (1-t)/4*low+t*excess ≤ gain-3/4*a := by
  have h1 := mul_le_mul_of_nonneg_left aBound (show 0 ≤ (1-t)/4 by linarith)
  have h2 := mul_le_mul_of_nonneg_left bBound h
  linarith
theorem half (a b gain low excess : ℝ)
    (aBound : low ≤ a) (bBound : excess ≤ b-3/4*a)
    (chord : (1-1/2)*a+1/2*b ≤ gain) :
    low/8+excess/2 ≤ gain-3/4*a := by
  linarith [retention a b gain low excess (1/2) aBound bBound (by norm_num) (by norm_num) chord]
theorem outside (ordinary corrected middle t low : ℝ)
    (chord : middle ≤ (1-t)*ordinary + t*corrected)
    (h : 0 ≤ t) (bound : low ≤ ordinary-corrected) :
    t*low ≤ ordinary-middle := by
  linarith [mul_le_mul_of_nonneg_left bound h]
#print axioms savings
#print axioms retention
#print axioms half
#print axioms outside
end Segment
