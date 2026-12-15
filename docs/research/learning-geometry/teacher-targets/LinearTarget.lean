import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace LinearTarget
variable {ι : Type} (s : Finset ι)
noncomputable def applyRow (a x : ι → ℝ) := ∑ i ∈ s, a i * x i

theorem blendRow (a x y : ι → ℝ) (t : ℝ) :
    applyRow s a (fun i => (1-t)*x i+t*y i) =
    (1-t)*applyRow s a x + t*applyRow s a y := by
  unfold applyRow
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem solutions (a : ι → ι → ℝ) (x y z p q : ι → ℝ) (t : ℝ)
    (hx : ∀ i, applyRow s (a i) x = p i)
    (hy : ∀ i, applyRow s (a i) y = q i)
    (hz : ∀ i, applyRow s (a i) z = (1-t)*p i+t*q i)
    (hu : Function.Injective (fun v : ι → ℝ => fun i => applyRow s (a i) v)) :
    z = fun i => (1-t)*x i+t*y i := by
  apply hu
  funext i
  change applyRow s (a i) z = applyRow s (a i) _
  rw [hz, blendRow, hx, hy]
#print axioms blendRow
#print axioms solutions
end LinearTarget
