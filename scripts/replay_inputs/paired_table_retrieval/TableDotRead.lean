import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

namespace TableDotRead

/-- Dot product of the two concatenated categorical one-hot fields. -/
def fieldScore {X Y : Type} [DecidableEq X] [DecidableEq Y]
    (query key : X × Y) : ℕ :=
  (if query.1 = key.1 then 1 else 0) + (if query.2 = key.2 then 1 else 0)

theorem exact_cell_strict {X Y : Type} [DecidableEq X] [DecidableEq Y]
    (query other : X × Y) (wrong : other ≠ query) :
    fieldScore query other < fieldScore query query := by
  by_cases ha : query.1 = other.1
  · by_cases hb : query.2 = other.2
    · exact (wrong (Prod.ext ha.symm hb.symm)).elim
    · simp [fieldScore, ha, hb]
  · by_cases hb : query.2 = other.2
    · simp [fieldScore, ha, hb]
    · simp [fieldScore, ha, hb]

/-- A checkerboard has the same label at the exact and diagonal cells. Adjacent
cells have the opposite label. Return the softmax read aligned to the true sign. -/
noncomputable def readMargin (a b : ℝ) : ℝ :=
  (Real.exp (a + b) - Real.exp a - Real.exp b + 1) /
  (Real.exp (a + b) + Real.exp a + Real.exp b + 1)

theorem margin_factors (a b : ℝ) :
    readMargin a b =
      ((Real.exp a - 1) * (Real.exp b - 1)) /
      ((Real.exp a + 1) * (Real.exp b + 1)) := by
  unfold readMargin
  rw [Real.exp_add]
  congr 1 <;> ring

theorem read_correct_when_both_match_weighted {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    0 < readMargin a b := by
  have ea : 1 < Real.exp a := by
    simpa using Real.exp_lt_exp.mpr ha
  have eb : 1 < Real.exp b := by
    simpa using Real.exp_lt_exp.mpr hb
  rw [margin_factors]
  exact div_pos (mul_pos (sub_pos.mpr ea) (sub_pos.mpr eb)) (by positivity)

theorem no_read_margin_without_left (b : ℝ) : readMargin 0 b = 0 := by
  rw [margin_factors]
  simp

theorem no_read_margin_without_right (a : ℝ) : readMargin a 0 = 0 := by
  rw [margin_factors]
  simp

#print axioms exact_cell_strict
#print axioms margin_factors
#print axioms read_correct_when_both_match_weighted
#print axioms no_read_margin_without_left
#print axioms no_read_margin_without_right

end TableDotRead
