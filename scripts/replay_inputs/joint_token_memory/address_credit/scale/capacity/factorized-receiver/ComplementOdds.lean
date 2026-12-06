import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace ComplementOdds

/-- Relative odds of two tokens outside the shortlist are invariant
under common rescaling, provided both denominators are defined. -/
theorem odds_of_scaled_pair {a b c : ℝ} (hb : b ≠ 0) (hc : c ≠ 0) :
    (c * a) / (c * b) = a / b := by
  apply (div_eq_div_iff (mul_ne_zero hc hb) hb).2
  ring

/-- The determinant compares pairwise odds without any division. -/
theorem mixture_pair_drift (a b x y g h : ℝ) :
    ((1-h)*a+h*x)*((1-g)*b+g*y) -
      ((1-g)*a+g*x)*((1-h)*b+h*y) = (h-g)*(x*b-a*y) := by
  ring

/-- A nontrivial gate change preserves these odds precisely when both
fixed mixture endpoints have the same odds for the pair. -/
theorem mixture_odds_eq_iff {a b x y g h : ℝ} (hne : h ≠ g)
    (hb1 : (1-h)*b+h*y ≠ 0) (hb2 : (1-g)*b+g*y ≠ 0) :
    ((1-h)*a+h*x)/((1-h)*b+h*y) = ((1-g)*a+g*x)/((1-g)*b+g*y) ↔
      x*b = a*y := by
  rw [div_eq_div_iff hb1 hb2, ← sub_eq_zero, mixture_pair_drift, mul_eq_zero]
  simp [sub_ne_zero.mpr hne, sub_eq_zero]

#print axioms odds_of_scaled_pair
#print axioms mixture_pair_drift
#print axioms mixture_odds_eq_iff

end ComplementOdds
