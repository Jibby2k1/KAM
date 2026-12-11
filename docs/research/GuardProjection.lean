import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace GuardProjection

def score {I : Type*} (indices : Finset I) (guard move : I → ℝ) : ℝ :=
  ∑ i ∈ indices, guard i * move i

noncomputable def amount {I : Type*} (indices : Finset I) (guard move : I → ℝ) : ℝ :=
  max (score indices guard move) 0 / score indices guard guard

/-- The guard's first-order score after projection is exactly the negative part of the old score. -/
theorem projected_score {I : Type*} (indices : Finset I) (g d : I → ℝ)
    (hg : score indices g g ≠ 0) :
    score indices g (fun i => d i - amount indices g d * g i) =
      min (score indices g d) 0 := by
  let c := amount indices g d
  have hRewrite :
      score indices g (fun i => d i - c * g i) =
        score indices g d - c * score indices g g := by
    unfold score
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  change score indices g (fun i => d i - c * g i) = _
  rw [hRewrite]
  have hCancel : c * score indices g g = max (score indices g d) 0 := by
    simp [c, amount, div_mul_cancel₀ _ hg]
  rw [hCancel]
  by_cases h : score indices g d ≤ 0
  · simp [max_eq_right h, min_eq_left h]
  · have h' := le_of_lt (lt_of_not_ge h)
    simp [max_eq_left h', min_eq_right h']

/-- A contrast which already has nonpositive score is unchanged coordinatewise. -/
theorem preserves_feasible {I : Type*} (indices : Finset I) (g d : I → ℝ)
    (hd : score indices g d ≤ 0) (i : I) :
    d i - amount indices g d * g i = d i := by
  simp [amount, max_eq_right hd]

/-- This is the smallest nonnegative correction coefficient along the guard. -/
theorem smallest_normal_coefficient (proposal normSq coefficient : ℝ)
    (hn : 0 < normSq) (hc : 0 ≤ coefficient) (hf : proposal - coefficient * normSq ≤ 0) :
    max proposal 0 / normSq ≤ coefficient := by
  apply (div_le_iff₀ hn).2
  exact max_le (sub_nonpos.mp hf) (mul_nonneg hc hn.le)

#print axioms projected_score
#print axioms preserves_feasible
#print axioms smallest_normal_coefficient

end GuardProjection
