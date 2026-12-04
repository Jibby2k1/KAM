import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace RowCrossing

structure Margins where
  hostRowHostRest : ℝ
  donorRowHostRest : ℝ
  hostRowDonorRest : ℝ
  donorRowDonorRest : ℝ

def hostRestEffect (x : Margins) : ℝ :=
  x.donorRowHostRest - x.hostRowHostRest

def donorRestEffect (x : Margins) : ℝ :=
  x.donorRowDonorRest - x.hostRowDonorRest

noncomputable def rowEffect (x : Margins) : ℝ :=
  (hostRestEffect x + donorRestEffect x) / 2

noncomputable def contextEffect (x : Margins) : ℝ :=
  ((x.hostRowDonorRest - x.hostRowHostRest) +
    (x.donorRowDonorRest - x.donorRowHostRest)) / 2

def interaction (x : Margins) : ℝ :=
  donorRestEffect x - hostRestEffect x

theorem diagonal_decomposition (x : Margins) :
    x.donorRowDonorRest - x.hostRowHostRest = rowEffect x + contextEffect x := by
  unfold rowEffect contextEffect hostRestEffect donorRestEffect
  ring

theorem smaller_conditional_row_effect (x : Margins) :
    min (hostRestEffect x) (donorRestEffect x) =
      rowEffect x - |interaction x| / 2 := by
  unfold rowEffect interaction
  by_cases h : hostRestEffect x ≤ donorRestEffect x
  · rw [min_eq_left h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring
  · have h' : donorRestEffect x ≤ hostRestEffect x := le_of_lt (lt_of_not_ge h)
    rw [min_eq_right h', abs_of_nonpos (sub_nonpos.mpr h')]
    ring

theorem both_directional_effects_iff (x : Margins) :
    (0 < hostRestEffect x ∧ 0 < donorRestEffect x) ↔
      |interaction x| / 2 < rowEffect x := by
  rw [← lt_min_iff, smaller_conditional_row_effect, sub_pos]

theorem both_strict_label_crossings_imply_effects (x : Margins)
    (hh : x.hostRowHostRest < 0) (dh : 0 < x.donorRowHostRest)
    (hd : x.hostRowDonorRest < 0) (dd : 0 < x.donorRowDonorRest) :
    |interaction x| / 2 < rowEffect x := by
  apply (both_directional_effects_iff x).mp
  unfold hostRestEffect donorRestEffect
  exact ⟨by linarith, by linarith⟩

theorem positive_mean_does_not_force_both_contexts :
    ∃ x : Margins, 0 < rowEffect x ∧ hostRestEffect x < 0 ∧
      x.hostRowHostRest < 0 ∧ 0 < x.donorRowDonorRest := by
  let x : Margins := ⟨-2, -3, -4, 2⟩
  refine ⟨x, ?_, ?_, ?_, ?_⟩ <;>
    norm_num [x, rowEffect, hostRestEffect, donorRestEffect]

#print axioms diagonal_decomposition
#print axioms smaller_conditional_row_effect
#print axioms both_directional_effects_iff
#print axioms both_strict_label_crossings_imply_effects
#print axioms positive_mean_does_not_force_both_contexts

end RowCrossing
