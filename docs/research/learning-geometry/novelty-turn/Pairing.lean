import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Pairing
open Real
noncomputable def loss (y z : ℝ) := log (1 + exp z) - y*z
-- For fixed position and common baseline, the convex terms cancel exactly.
theorem exchange (a b u v z : ℝ) :
    loss a (z+v) + loss b (z+u) - (loss a (z+u) + loss b (z+v)) =
    (a-b)*(u-v) := by
  unfold loss
  ring

variable {ι : Type} (s : Finset ι) (y u : ι → ℝ)
theorem allPairs (z : ℝ) :
    (∑ i ∈ s, ∑ j ∈ s, (loss (y i) (z + u j) + loss (y j) (z + u i) -
      (loss (y i) (z + u i) + loss (y j) (z + u j)))) =
    2 * ((s.card : ℝ) * (∑ i ∈ s, y i * u i) - (∑ i ∈ s, y i) * (∑ i ∈ s, u i)) := by
  have aux (i j : ι) :
      loss (y i) (z + u j) + loss (y j) (z + u i) -
      (loss (y i) (z + u i) + loss (y j) (z + u j)) =
      y i*u i - y i*u j - y j*u i + y j*u j := by
    rw [exchange];ring
  simp only [aux, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
    nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul]
  ring

theorem centered (m n : ℝ) (hy : ∑ i ∈ s, y i = s.card * m)
    (hu : ∑ i ∈ s, u i = s.card * n) :
    (∑ i ∈ s, (y i - m)*(u i - n)) = (∑ i ∈ s, y i*u i) - s.card*m*n := by
  simp only [sub_mul,mul_sub, Finset.sum_sub_distrib, Finset.sum_const,
    nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul, hy, hu]
  ring
#print axioms exchange
#print axioms allPairs
#print axioms centered
end Pairing
