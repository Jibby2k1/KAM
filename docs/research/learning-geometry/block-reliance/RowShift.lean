import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace RowShift
noncomputable section
variable {ι : Type}

def attention (s : Finset ι) (z : ι → ℝ) (i : ι) : ℝ :=
  Real.exp (z i) / ∑ j ∈ s, Real.exp (z j)

theorem invariant (s : Finset ι) (z : ι → ℝ) (c : ℝ) (i : ι) :
    attention s (fun j => z j + c) i = attention s z i := by
  unfold attention
  simp only [Real.exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos c).ne'

theorem distance (s : Finset ι) (dot normK : ι → ℝ) (normQ scale : ℝ) (i : ι) :
    attention s (fun j => -(normQ - 2 * dot j + normK j) / (2 * scale)) i =
    attention s (fun j => (dot j - normK j / 2) / scale) i := by
  have eq : (fun j => -(normQ - 2 * dot j + normK j) / (2 * scale)) =
      (fun j => (dot j - normK j / 2) / scale + (-normQ / (2 * scale))) := by
    funext j
    simp only [div_eq_mul_inv, mul_inv_rev]
    ring
  rw [eq]
  exact invariant s _ _ i

theorem contributions (a b c d : ℝ) :
    ((b-a)+(d-c))/2 + ((c-a)+(d-b))/2 = d-a := by ring

theorem dominance (a b c d : ℝ) :
    ((b-a)+(d-c))/2 - ((c-a)+(d-b))/2 = b-c := by ring
end
end RowShift
#print axioms RowShift.invariant
#print axioms RowShift.distance
#print axioms RowShift.contributions
#print axioms RowShift.dominance
