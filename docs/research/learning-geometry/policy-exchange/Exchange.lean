import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Ring

namespace Exchange
variable {ι : Type} [Fintype ι]
noncomputable section

def dot (x y : ι → ℝ) := ∑ i, x i * y i
def move (x u : ι → ℝ) (d : ℝ) := fun i => x i + d * u i
def patch (x y u : ι → ℝ) := move x u (dot y u - dot x u)

theorem projection (x u v : ι → ℝ) (d : ℝ) :
    dot (move x u d) v = dot x v + d * dot u v := by
  simp only [dot, move, add_mul, mul_assoc, Finset.sum_add_distrib, Finset.mul_sum]

theorem coordinate (x y u : ι → ℝ) (hu : dot u u = 1) :
    dot (patch x y u) u = dot y u := by
  rw [patch, projection, hu]
  ring

theorem untouched (x y u v : ι → ℝ) (hv : dot u v = 0) :
    dot (patch x y u) v = dot x v := by
  rw [patch, projection, hv]
  ring

theorem restore (x y u : ι → ℝ) (hu : dot u u = 1) :
    patch (patch x y u) (patch y x u) u = x := by
  rw [patch, coordinate y x u hu, coordinate x y u hu]
  funext i
  simp only [patch, move]
  ring

theorem lengthSq (x u : ι → ℝ) (d : ℝ) :
    dot (move x u d - x) (move x u d - x) = d^2 * dot u u := by
  unfold dot
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  simp only [Pi.sub_apply, move]
  ring

theorem matched (x y u v : ι → ℝ) (hu : dot u u = 1) (hv : dot v v = 1) :
    let d := dot y u - dot x u
    dot (patch x y u - x) (patch x y u - x) =
    dot (move x v d - x) (move x v d - x) := by
  simp only [patch, lengthSq, hu, hv]
end
end Exchange
#print axioms Exchange.projection
#print axioms Exchange.coordinate
#print axioms Exchange.untouched
#print axioms Exchange.restore
#print axioms Exchange.lengthSq
#print axioms Exchange.matched
