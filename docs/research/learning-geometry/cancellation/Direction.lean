import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Direction
open Real
theorem secant (x y : ℝ) (a : 1896 ≤ x) (b : x ≤ y) (c : y ≤ 2045) :
    ((y-x)-1896*(log y-log x)) * (2045*(log y-log x)-(y-x)) ≥ 0 := by
  have hx : 0 < x := by linarith
  have hy : 0 < y := by linarith
  have u := log_le_sub_one_of_pos (div_pos hy hx)
  have v := log_le_sub_one_of_pos (div_pos hx hy)
  rw [log_div hy.ne' hx.ne'] at u
  rw [log_div hx.ne' hy.ne'] at v
  have i := (le_div_iff₀ hx).mp (show log y-log x + 1 ≤ y/x by linarith)
  have j := (le_div_iff₀ hy).mp (show log x-log y + 1 ≤ x/y by linarith)
  have m := log_le_log hx b
  exact mul_nonneg (by nlinarith [mul_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr m)])
    (by nlinarith [mul_nonneg (sub_nonneg.mpr c) (sub_nonneg.mpr m)])

theorem sumBound {ι : Type} (s : Finset ι) (x y : ι → ℝ)
    (h : ∀ i ∈ s, (x i-1896*y i)*(2045*y i-x i) ≥ 0) :
    (∑ i ∈ s, x i ^ 2) + (1896*2045)*(∑ i ∈ s, y i ^ 2) ≤
    3941*(∑ i ∈ s, x i*y i) := by
  rw [Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i hi => by nlinarith [h i hi]

theorem contrast (a b c : ℝ) (h : a^2 + (1896*2045)*b^2 ≤ 3941*c) :
    52^2 * (a*b-c) ≤ a*b+c := by
  nlinarith [sq_nonneg (a - 1970*b), sq_nonneg b]
#print axioms secant
#print axioms sumBound
#print axioms contrast
end Direction
