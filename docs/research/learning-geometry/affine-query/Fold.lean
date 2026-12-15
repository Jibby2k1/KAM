import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Fold
variable {E F : Type} [AddCommGroup E] [AddCommGroup F]
theorem absorb (Q : E →+ F) (W : F →+ F) (x : E) (b c : F) :
    Q x + b + (W (Q x + b) + c) =
    (Q + W.comp Q) x + (b + W b + c) := by
  rw [map_add]
  change Q x + b + (W (Q x) + W b + c) = Q x + W (Q x) + (b + W b + c)
  abel
theorem shift (W : F →+ F) (q d c : F) :
    (q + d) + (W (q + d) + (c - W d - d)) = q + (W q + c) := by
  rw [map_add]
  abel
theorem residual (W : F →+ F) (q d c y : F) :
    (y - d) - (W (q + d) + (c - W d - d)) = y - (W q + c) := by
  rw [map_add]
  abel
variable {ι : Type} (s : Finset ι) (e d : ι → ℝ)
theorem split (orth : ∑ i ∈ s, e i * d i = 0) :
    ∑ i ∈ s, (e i - d i)^2 = (∑ i ∈ s, (e i)^2) + ∑ i ∈ s, (d i)^2 := by
  calc
    _ = ∑ i ∈ s, ((e i)^2 + (d i)^2 - 2 * (e i * d i)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, orth, mul_zero, sub_zero]
theorem best (orth : ∑ i ∈ s, e i * d i = 0) :
    (∑ i ∈ s, (e i)^2) ≤ ∑ i ∈ s, (e i - d i)^2 := by
  rw [split s e d orth]
  exact le_add_of_nonneg_right (Finset.sum_nonneg (fun _ _ => sq_nonneg _))
end Fold
#print axioms Fold.absorb
#print axioms Fold.shift
#print axioms Fold.residual
#print axioms Fold.split
#print axioms Fold.best
