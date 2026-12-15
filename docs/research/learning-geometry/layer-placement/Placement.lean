import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Placement
open Finset
variable {ι : Type} (s : Finset ι) (x y : ι → ℝ)
theorem scale (a : ℝ) :
    (∑ i ∈ s, (a*y i)^2) = a^2 * ∑ i ∈ s, y i ^ 2 := by
  rw [mul_sum]
  apply sum_congr rfl
  intros
  ring
theorem unique (a b u v : ℝ) (hv : 0 < v) (ha : 0 < a) (hb : 0 < b)
    (h : a^2*v = u) (k : b^2*v = u) : a = b := by
  have e : (a-b)*(a+b)*v = 0 := by linarith
  have g : (a-b)*(a+b) = 0 := (mul_eq_zero.mp e).resolve_right hv.ne'
  exact sub_eq_zero.mp ((mul_eq_zero.mp g).resolve_right (add_pos ha hb).ne')
theorem distance (h : ∑ i ∈ s, (y i)^2 = ∑ i ∈ s, (x i)^2) :
    (∑ i ∈ s, (x i-y i)^2) =
    2*((∑ i ∈ s, (x i)^2) - (∑ i ∈ s, x i*y i)) := by
  calc
    _ = ∑ i ∈ s, ((x i)^2 + (y i)^2 - 2*(x i*y i)) := by
      apply sum_congr rfl
      intros
      ring
    _ = _ := by rw [sum_sub_distrib, sum_add_distrib, ← mul_sum, h]; ring
theorem drift (u v u' v' a : ℝ) (h : a^2*v = u) :
    a^2*v' - u' = a^2*(v'-v) - (u'-u) := by linarith
theorem bound (u v u' v' a d e : ℝ) (h : a^2*v = u)
    (p : |v'-v| ≤ d) (q : |u'-u| ≤ e) : |a^2*v'-u'| ≤ a^2*d+e := by
  rw [drift u v u' v' a h]
  apply le_trans (abs_sub _ _)
  rw [abs_mul, abs_of_nonneg (sq_nonneg a)]
  exact add_le_add (mul_le_mul_of_nonneg_left p (sq_nonneg a)) q
end Placement
#print axioms Placement.scale
#print axioms Placement.unique
#print axioms Placement.distance
#print axioms Placement.drift
#print axioms Placement.bound
