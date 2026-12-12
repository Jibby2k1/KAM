import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
open scoped BigOperators
namespace Prediction
variable {ι : Type} [Fintype ι]
noncomputable def mean (p v : ι → ℝ) : ℝ := ∑ i, p i * v i

theorem center (p v : ι → ℝ) (hp : ∑ i, p i = 1) (c : ℝ) :
    mean p (fun i => v i + c) = mean p v + c := by
  unfold mean
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hp, one_mul]

theorem nll (p z v : ι → ℝ) (hp : ∑ i, p i = 1) (a b : ℝ) (y : ι) :
    (b - (z y + v y)) - (a - z y) =
    mean p (fun i => (z i - a) - ((z i + v i) - b)) + (mean p v - v y) := by
  have eq : (fun i => (z i - a) - ((z i + v i) - b)) =
            (fun i => (b - a) - v i) := by funext i; ring
  rw [eq]
  unfold mean
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul]
  ring

theorem variance (p v : ι → ℝ) (hp : ∑ i, p i = 1) :
    mean p (fun i => (v i - mean p v)^2) =
    mean p (fun i => (v i)^2) - (mean p v)^2 := by
  let m := mean p v
  have h : ∀ i, p i * (v i - m)^2 =
      p i * (v i)^2 - p i * v i * (2*m) + p i * m^2 := by intro i; ring
  change (∑ i, p i * (v i - m)^2) = (∑ i, p i * (v i)^2) - m^2
  simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul]
  change _ - m * (2*m) + m^2 = _
  ring
end Prediction
#print axioms Prediction.center
#print axioms Prediction.nll
#print axioms Prediction.variance
