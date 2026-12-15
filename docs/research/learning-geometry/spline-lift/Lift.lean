import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Lift
open Real
noncomputable section
variable {ι : Type} (s : Finset ι) (p q : ι → ℝ)
def drift := ∑ i ∈ s, p i * (log (p i) - log (q i))
def avg (d : ι → ℝ) := ∑ i ∈ s, p i * d i

theorem nonnegative (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (a : ∑ i ∈ s, p i = 1) (b : ∑ i ∈ s, q i = 1) : 0 ≤ drift s p q := by
  have l : (∑ i ∈ s, (p i - q i)) ≤ drift s p q := by
    apply Finset.sum_le_sum
    intro i hi
    have u := hp i hi
    have v := hq i hi
    have h := Real.log_le_sub_one_of_pos (div_pos v u)
    rw [log_div v.ne' u.ne'] at h
    have g := mul_le_mul_of_nonneg_left h u.le
    rw [mul_sub (p i) (q i / p i), mul_div_cancel₀ _ u.ne'] at g
    linarith
  rwa [Finset.sum_sub_distrib, a, b, sub_self] at l

theorem tilt (x t z : ℝ) (hx : 0 < x) (hz : 0 < z) :
    log (x * exp t / z) - log x = t - log z := by
  rw [log_div (mul_pos hx (exp_pos _)).ne' hz.ne', log_mul hx.ne' (exp_pos _).ne', log_exp]
  ring

theorem balance (d : ι → ℝ) (k : ℝ) (a : ∑ i ∈ s, p i = 1)
    (h : ∀ i ∈ s, log (q i) - log (p i) = d i - k) :
    drift s p q = k - avg s p d := by
  unfold drift avg
  calc
    _ = ∑ i ∈ s, (p i * k - p i * d i) := by
      apply Finset.sum_congr rfl
      intro i hi
      rw [show log (p i) - log (q i) = k - d i by linarith [h i hi]]
      ring
    _ = _ := by rw [Finset.sum_sub_distrib, ← Finset.sum_mul, a, one_mul]

theorem improves (d : ι → ℝ) (k : ℝ) (a : ∑ i ∈ s, p i = 1)
    (h : ∀ i ∈ s, log (q i) - log (p i) = d i - k) (y : ι) (hy : y ∈ s) :
    -log (q y) < -log (p y) ↔ drift s p q < d y - avg s p d := by
  rw [balance s p q d k a h]
  constructor <;> intro u <;> linarith [h y hy]
end
end Lift
#print axioms Lift.nonnegative
#print axioms Lift.tilt
#print axioms Lift.balance
#print axioms Lift.improves
