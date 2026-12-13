import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Centered
noncomputable section
variable {ι : Type} (s : Finset ι) (p a u : ι → ℝ)

def signal (x : ι → ℝ) (b : ℝ) := ∑ i ∈ s, (x i - b)*u i

theorem split (b : ℝ) :
    (∑ i ∈ s, p i * u i) = signal s u p b + b * ∑ i ∈ s, u i := by
  unfold signal
  simp only [sub_mul, Finset.sum_sub_distrib, Finset.mul_sum]
  ring

theorem centeredDual (b c : ℝ) (h : ∑ i ∈ s, (p i - b) = 0)
    (k : ∑ i ∈ s, (u i - c) = 0) :
    signal s u p b = ∑ i ∈ s, p i * (u i - c) := by
  calc
    _ = ∑ i ∈ s, (p i - b) * (u i - c) := by
      simp only [signal, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h, zero_mul, sub_zero]
    _ = _ := by
      simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, k, mul_zero, sub_zero]

theorem bound (b d c : ℝ) (hp : ∑ i ∈ s, (p i - b) = 0)
    (ha : ∑ i ∈ s, (a i - d) = 0) (hu : ∑ i ∈ s, (u i - c) = 0) :
    (signal s u p b - signal s u a d)^2 ≤
    (∑ i ∈ s, (p i - a i)^2) * ∑ i ∈ s, (u i - c)^2 := by
  rw [centeredDual s p u b c hp hu, centeredDual s a u d c ha hu,
      ← Finset.sum_sub_distrib]
  simp_rw [← sub_mul]
  exact Finset.sum_mul_sq_le_sq_mul_sq s (fun i => p i - a i) (fun i => u i - c)

theorem preserve (b d c : ℝ) (hp : ∑ i ∈ s, (p i - b) = 0)
    (ha : ∑ i ∈ s, (a i - d) = 0) (hu : ∑ i ∈ s, (u i - c) = 0)
    (positive : 0 < signal s u a d)
    (small : (∑ i ∈ s, (p i - a i)^2) * (∑ i ∈ s, (u i - c)^2) < (signal s u a d)^2) :
    0 < signal s u p b := by
  have h := lt_of_le_of_lt (bound s p a u b d c hp ha hu) small
  by_contra! hn
  nlinarith [mul_nonpos_of_nonpos_of_nonneg hn positive.le]

#print axioms split
#print axioms centeredDual
#print axioms bound
#print axioms preserve
end
end Centered
