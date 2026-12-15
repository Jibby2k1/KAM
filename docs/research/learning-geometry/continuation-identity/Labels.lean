import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
namespace Labels
open Finset
variable {I : Type} [Fintype I]
theorem spectrum (p : I → ℝ) (σ : Equiv.Perm I) (f : ℝ → ℝ) :
    ∑ i, f (p (σ i)) = ∑ i, f (p i) := Equiv.sum_comp σ (fun i => f (p i))
theorem disjointLoss (loss : ℝ → ℝ) (x y : ℝ) (hit : Prop) [Decidable hit] :
    loss y - loss x = (loss (if hit then y else x) - loss x) +
      (loss (if hit then x else y) - loss x) := by
  by_cases h : hit <;> simp [h]
theorem pairing (p q r s : ℝ) :
    p*r + q*s - (p*s + q*r) = (p-q)*(r-s) := by ring
#print axioms spectrum
#print axioms disjointLoss
#print axioms pairing
end Labels
