import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Abel
namespace Offset
variable {E F : Type} [AddCommGroup E] [AddCommGroup F]
variable (V V₀ : E →+ F) (W : F →+ E) (A : E ≃+ E) (D R : F ≃+ F)
variable (b μ b₀ μ₀ : F)
theorem system (h : ∀ x, V₀ (A x) = D (V x)) :
    V₀ (A (W (R.symm μ₀ - μ))) + b₀ = D b ↔
    D.symm b₀ + V (W (R.symm μ₀)) = b + V (W μ) := by
  rw [h, ← D.symm.injective.eq_iff, map_add, D.symm_apply_apply, D.symm_apply_apply,
      map_sub W, map_sub V]
  constructor
  · intro hx
    rw [← hx]
    abel
  · intro hx
    have h' := congrArg (fun z => z - V (W μ)) hx
    calc
      _ = D.symm b₀ + V (W (R.symm μ₀)) - V (W μ) := by abel
      _ = b + V (W μ) - V (W μ) := h'
      _ = b := by abel
theorem zeroObstruction (h : ∀ x, V₀ (A x) = D (V x)) (hb : b ≠ 0) :
    V₀ (A (W (R.symm 0 - 0))) + 0 ≠ D b := by
  intro he
  have k := (system V V₀ W A D R b 0 0 0 h).mp he
  simp only [map_zero, add_zero] at k
  exact hb k.symm
end Offset
#print axioms Offset.system
#print axioms Offset.zeroObstruction
