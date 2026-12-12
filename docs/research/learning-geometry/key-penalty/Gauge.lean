import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace Gauge
variable {ι : Type} [Fintype ι]
noncomputable section

def ip (a b : ι → ℝ) : ℝ := ∑ i, a i * b i

def score (q k : ι → ℝ) (c : ℝ) := ip q k - c * ip k k / 2

theorem reciprocal (q k : ι → ℝ) (r : ℝ) (hr : r ≠ 0) :
    score (fun i => q i / r) (fun i => r * k i) 1 = score q k (r ^ 2) := by
  have h : ip (fun i => q i / r) (fun i => r * k i) = ip q k := by
    unfold ip
    apply Finset.sum_congr rfl
    intro i _
    field_simp
  have j : ip (fun i => r * k i) (fun i => r * k i) = r^2 * ip k k := by
    unfold ip
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  unfold score
  rw [h,j,one_mul]

def augmented (u g : ι → ℝ) := fun i => g i + u i * ip u g

theorem energy (u g : ι → ℝ) :
    ip g (augmented u g) = ip g g + (ip u g)^2 := by
  unfold augmented ip
  simp only [mul_add, Finset.sum_add_distrib]
  congr 1
  rw [pow_two, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem no_less (u g : ι → ℝ) :
    ip g g ≤ ip g (augmented u g) := by
  rw [energy]
  exact le_add_of_nonneg_right (sq_nonneg _)

theorem orthogonal (u g : ι → ℝ) (h : ip u g = 0) : augmented u g = g := by
  funext i
  simp [augmented,h]

theorem parallel (u : ι → ℝ) :
    augmented u u = fun i => (1 + ip u u) * u i := by
  funext i
  unfold augmented
  ring

end
end Gauge
#print axioms Gauge.reciprocal
#print axioms Gauge.energy
#print axioms Gauge.no_less
#print axioms Gauge.orthogonal
#print axioms Gauge.parallel
