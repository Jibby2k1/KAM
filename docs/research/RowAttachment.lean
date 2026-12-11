import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace RowAttachment

/-- A scalar encoding using the unconditioned sum of four cell contributions. -/
def columnSummary (encode : ℝ → ℝ) (gold donor sham₁ sham₂ : ℝ) : ℝ :=
  encode gold + encode donor + encode sham₁ + encode sham₂

theorem column_invariant (encode : ℝ → ℝ) (g d s t : ℝ) :
    columnSummary encode g d s t = columnSummary encode d g s t ∧
    columnSummary encode g d s t = columnSummary encode g d t s := by
  unfold columnSummary
  constructor <;> ring

/-- A frozen question-dependent read over the unconditioned summary cannot
    satisfy both opposite signs under the genuine swap. -/
theorem marginal_cannot_reverse (encode score : ℝ → ℝ) (g d s t : ℝ) :
    ¬ (0 < score (columnSummary encode g d s t) ∧
      score (columnSummary encode d g s t) < 0) := by
  rw [← (column_invariant encode g d s t).1]
  exact fun h => (not_lt_of_ge (le_of_lt h.1)) h.2

/-- A tied option score can condition on the value attached to the queried row. -/
noncomputable def attachedMargin (value left right : ℝ) : ℝ :=
  - (value - right)^2 + (value - left)^2

theorem attached_is_antisymmetric (value left right : ℝ) :
    attachedMargin value left right = -attachedMargin value right left := by
  unfold attachedMargin
  ring

theorem attached_reads_genuine_swap (g d : ℝ) (distinct : g ≠ d) :
    attachedMargin g g d < 0 ∧ 0 < attachedMargin d g d := by
  have h : 0 < (g - d)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr distinct)
  have h' : 0 < (d - g)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr distinct.symm)
  simp only [attachedMargin, sub_self, ne_eq, zero_pow, OfNat.ofNat_ne_zero, not_false_eq_true,
    neg_zero, zero_add, add_zero]
  exact ⟨neg_lt_zero.mpr h,h'⟩

/-- An ideal read of the queried row is independent of the two sham cells. -/
noncomputable def readAnchor (g _d _s _t left right : ℝ) : ℝ :=
  attachedMargin g left right

theorem attached_sham_invariant (g d s t left right : ℝ) :
    readAnchor g d s t left right = readAnchor g d t s left right := rfl

#print axioms column_invariant
#print axioms marginal_cannot_reverse
#print axioms attached_is_antisymmetric
#print axioms attached_reads_genuine_swap
#print axioms attached_sham_invariant
end RowAttachment
