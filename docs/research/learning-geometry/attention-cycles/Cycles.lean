import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring
namespace Cycles
def loop (d : ℕ → ℕ → ℝ) (n i j : ℕ) := d i j - d i 0 - d n j + d n 0
theorem criterion (d : ℕ → ℕ → ℝ) (n : ℕ) :
    (∀ i j, j ≤ i → i ≤ n → loop d n i j = 0) ↔
    ∃ a b : ℕ → ℝ, ∀ i j, j ≤ i → i ≤ n → d i j = a i + b j := by
  constructor
  · intro h
    refine ⟨fun i => d i 0, fun j => d n j - d n 0, ?_⟩
    intro i j h₁ h₂
    have z := h i j h₁ h₂
    unfold loop at z
    calc
      _ = (d i j - d i 0 - d n j + d n 0) + (d i 0 + (d n j - d n 0)) := by abel
      _ = _ := by rw [z, zero_add]
  · rintro ⟨a,b,h⟩ i j h₁ h₂
    unfold loop
    rw [h i j h₁ h₂,h i 0 (Nat.zero_le i) h₂,h n j (le_trans h₁ h₂) le_rfl,
      h n 0 (Nat.zero_le n) le_rfl]
    abel
variable {E : Type} (s : Finset E) (p r t a b : E → ℝ)
noncomputable def kl (x y : E → ℝ) :=
  ∑ i ∈ s, x i * (Real.log (x i) - Real.log (y i))
theorem projection (h : ∀ i ∈ s, Real.log (t i) - Real.log (r i) = a i + b i)
    (rows : ∑ i ∈ s, (p i - t i)*a i = 0)
    (cols : ∑ i ∈ s, (p i - t i)*b i = 0) :
    kl s p r = kl s p t + kl s t r := by
  unfold kl
  calc
    _ = ∑ i ∈ s, (p i * (Real.log (p i) - Real.log (t i)) +
        t i * (Real.log (t i) - Real.log (r i)) +
        (p i - t i)*a i + (p i - t i)*b i) := by
      refine Finset.sum_congr rfl ?_
      intro i hi
      have z := h i hi
      rw [show Real.log (r i) = Real.log (t i) - (a i + b i) from by
        rw [← z]; abel]
      ring
    _ = _ := by rw [Finset.sum_add_distrib,Finset.sum_add_distrib,
      Finset.sum_add_distrib,rows,cols,add_zero,add_zero]
end Cycles
#print axioms Cycles.criterion
#print axioms Cycles.projection
