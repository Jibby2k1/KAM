import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Center
variable {ι : Type} (s : Finset ι) (x μ w : ι → ℝ)
noncomputable def dot (u v : ι → ℝ) := ∑ i ∈ s, u i * v i

theorem transport (b k : ℝ) (hk : k ≠ 0) :
    k * ((b + dot s μ w) / k) + dot s (fun i => x i - μ i) w =
      b + dot s x w := by
  rw [mul_div_cancel₀ _ hk]
  unfold dot
  simp only [sub_mul, Finset.sum_sub_distrib]
  ring

theorem intercept (a k : ℝ) :
    (k*a - dot s μ w) + dot s x w =
    k*a + dot s (fun i => x i - μ i) w := by
  unfold dot
  simp only [sub_mul, Finset.sum_sub_distrib]
  ring

theorem rate (η : ℝ) :
    -η + dot s μ (fun _ => -η) = (1 + ∑ i ∈ s, μ i) * (-η) := by
  unfold dot
  rw [← Finset.sum_mul]
  ring

theorem common_error (e : ι → ℝ) (m : ℝ) :
    dot s e x = dot s e (fun i => x i - m) + (∑ i ∈ s, e i)*m := by
  unfold dot
  simp only [mul_sub,Finset.sum_sub_distrib, ← Finset.sum_mul]
  ring

#print axioms transport
#print axioms intercept
#print axioms rate
#print axioms common_error
end Center
