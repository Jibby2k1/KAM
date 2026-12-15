import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Direction
variable {n : ℕ}
theorem gap (g u : Fin n → ℝ) (a : ℝ)
    (h : ∑ i, (u i)^2 = ∑ i, (a*g i)^2) :
    2*a*(∑ i, g i * (a*g i-u i)) = ∑ i, (a*g i-u i)^2 := by
  rw [Finset.mul_sum]
  calc
    _ = ∑ i, ((a*g i-u i)^2 + (a*g i)^2 - (u i)^2) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [Finset.sum_sub_distrib, Finset.sum_add_distrib,h,add_sub_cancel_right]
theorem optimal (g u : Fin n → ℝ) (a : ℝ) (ha : 0 < a)
    (h : ∑ i, (u i)^2 = ∑ i, (a*g i)^2) :
    0 ≤ ∑ i, g i * (a*g i-u i) := by
  have hp : 0 < 2*a := by linarith
  apply nonneg_of_mul_nonneg_right _ hp
  rw [gap g u a h]
  exact Finset.sum_nonneg (fun _ _ => sq_nonneg _)
theorem transfer (g u v : Fin n → ℝ) (a : ℝ)
    (h : ∑ i, (u i)^2 = ∑ i, (a*g i)^2) :
    2*a*(∑ i, v i * (a*g i-u i)) =
    (∑ i, (a*g i-u i)^2) + 2*a*(∑ i, (v i-g i)*(a*g i-u i)) := by
  rw [← gap g u a h, ← mul_add, ← Finset.sum_add_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring
end Direction
#print axioms Direction.gap
#print axioms Direction.optimal
#print axioms Direction.transfer
