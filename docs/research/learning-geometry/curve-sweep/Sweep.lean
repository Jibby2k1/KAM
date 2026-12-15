import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Sweep
noncomputable def extend (u v : ℝ) : ℝ := if 0 ≤ u then v else -v
noncomputable def crosses (u v : ℝ) : Prop := (0 ≤ u ∧ v < 0) ∨ (u < 0 ∧ 0 ≤ v)
theorem same (u v : ℝ) (h : ¬ crosses u v) : |v| = extend u v := by
  unfold crosses at h
  unfold extend
  split
  · rename_i a
    exact abs_of_nonneg (le_of_not_gt (fun k => h (Or.inl ⟨a,k⟩)))
  · rename_i a
    exact abs_of_neg (lt_of_not_ge (fun k => h (Or.inr ⟨lt_of_not_ge a,k⟩)))
theorem other (u v : ℝ) (h : crosses u v) : |v| - extend u v = 2*|v| := by
  rcases h with ⟨a,b⟩ | ⟨a,b⟩
  · rw [extend,if_pos a,abs_of_neg b]
    ring
  · rw [extend,if_neg (not_le_of_gt a),abs_of_nonneg b]
    ring
theorem budget (u v : ℝ) (h : crosses u v) :
    |u| + (|v| - extend u v)/2 = |v-u| := by
  rw [other u v h]
  rcases h with ⟨a,b⟩ | ⟨a,b⟩
  · rw [abs_of_nonneg a,abs_of_neg b,abs_of_neg (show v-u < 0 by linarith)]
    ring
  · rw [abs_of_neg a,abs_of_nonneg b,abs_of_nonneg (show 0 ≤ v-u by linarith)]
    ring
theorem margin (u v : ℝ) (h : |v-u| < |u|) : |v| = extend u v := by
  apply same
  intro c
  have eq := budget u v c
  rw [other u v c] at eq
  linarith [abs_nonneg v]
end Sweep
#print axioms Sweep.same
#print axioms Sweep.other
#print axioms Sweep.budget
#print axioms Sweep.margin
