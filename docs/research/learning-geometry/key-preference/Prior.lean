import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Abel
namespace Prior
variable {E F : Type} [AddCommGroup E] [AddCommGroup F]
variable (V : E →+ F) (W : F →+ E) (φ : F → F) (q c : E) (b μ : F)
def bend := q + W (φ (V q + b) - μ)
theorem shift (hc : V c = b) :
    bend V W φ (q+c) 0 μ = bend V W φ q b μ + c := by
  unfold bend
  rw [map_add, hc, add_zero]
  abel
theorem score (k : E →+ ℝ) (hc : V c = b) :
    k (bend V W φ (q+c) 0 μ) - k c = k (bend V W φ q b μ) := by
  rw [shift V W φ q c b μ hc, map_add, add_sub_cancel_right]
theorem difference (k : E →+ ℝ) (r : E) (hc : V c = b) :
    k (bend V W φ (q+c) 0 μ) - k (bend V W φ (r+c) 0 μ) =
    k (bend V W φ q b μ) - k (bend V W φ r b μ) := by
  rw [shift V W φ q c b μ hc,shift V W φ r c b μ hc,map_add,map_add]
  abel
theorem tilt (a b x y : ℝ) :
    Real.exp (a-x) / Real.exp (b-y) =
    Real.exp (a-b) * Real.exp (y-x) := by
  rw [← Real.exp_sub, ← Real.exp_add]
  congr 1
  abel
end Prior
#print axioms Prior.shift
#print axioms Prior.score
#print axioms Prior.difference
#print axioms Prior.tilt
