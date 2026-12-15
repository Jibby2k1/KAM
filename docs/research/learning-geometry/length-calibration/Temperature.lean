import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Temperature
variable {ι : Type} (s : Finset ι) (p t r x : ι → ℝ) (a b : ℝ)
noncomputable def kl (u v : ι → ℝ) :=
  ∑ i ∈ s, u i * (Real.log (u i) - Real.log (v i))
theorem split (hp : ∑ i ∈ s, p i = 1) (ht : ∑ i ∈ s, t i = 1)
    (h : ∀ i ∈ s, Real.log (t i) - Real.log (r i) = a*x i + b) :
    kl s p r = kl s p t + kl s t r + a * ∑ i ∈ s, (p i - t i)*x i := by
  unfold kl
  have hz : ∑ i ∈ s, (p i - t i) = 0 := by
    rw [Finset.sum_sub_distrib,hp,ht,sub_self]
  calc
    _ = ∑ i ∈ s, (p i * (Real.log (p i) - Real.log (t i)) +
       t i * (Real.log (t i) - Real.log (r i)) + a*((p i-t i)*x i) + b*(p i-t i)) := by
      refine Finset.sum_congr rfl ?_
      intro i hi
      rw [show Real.log (r i) = Real.log (t i) - (a*x i + b) from by
        rw [← h i hi]; ring]
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib,
        ← Finset.mul_sum, ← Finset.mul_sum,hz,mul_zero,add_zero]
theorem exact_fit (hp : ∑ i ∈ s, p i = 1) (ht : ∑ i ∈ s, t i = 1)
    (h : ∀ i ∈ s, Real.log (t i) - Real.log (r i) = a*x i + b)
    (he : ∑ i ∈ s, (p i-t i)*x i = 0) :
    kl s p r = kl s p t + kl s t r := by
  rw [split s p t r x a b hp ht h, he, mul_zero, add_zero]
theorem order (ha : 0 < a) (i j : ι) :
    a*x i + b ≤ a*x j + b ↔ x i ≤ x j := by
  rw [add_le_add_iff_right,mul_le_mul_iff_right₀ ha]
end Temperature
#print axioms Temperature.split
#print axioms Temperature.exact_fit
#print axioms Temperature.order
