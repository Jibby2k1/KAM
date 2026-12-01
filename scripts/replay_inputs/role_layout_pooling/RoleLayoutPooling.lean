import EvidenceBinding
import Mathlib.Data.Fintype.Prod

/-!
Pooling aligned real margins on a binary role × binary layout table.
Here false denotes the canonical orientation and true its flip.
-/

noncomputable section

namespace KAM.RoleLayoutPooling

abbrev Cell := Bool × Bool
abbrev Table := Cell → ℝ

def axisSign (flip : Bool) : ℝ := if flip then -1 else 1

def fullPool (m : Table) : ℝ :=
  (m (false, false) + m (false, true) + m (true, false) + m (true, true)) / 4

def roleBias (m : Table) : ℝ :=
  (m (false, false) + m (false, true) - m (true, false) - m (true, true)) / 4

def layoutBias (m : Table) : ℝ :=
  (m (false, false) - m (false, true) + m (true, false) - m (true, true)) / 4

def interaction (m : Table) : ℝ :=
  (m (false, false) - m (false, true) - m (true, false) + m (true, true)) / 4

/-- Reuse the existing aligned-quartet expansion with an explicit view index. -/
theorem reconstruct (m : Table) (role layout : Bool) :
    m (role, layout) = fullPool m + axisSign role * roleBias m +
      axisSign layout * layoutBias m + axisSign role * axisSign layout * interaction m := by
  obtain ⟨h00, h01, h10, h11⟩ := KAM.EvidenceBinding.aligned_quartet_expansion
    (m (false, false)) (m (false, true)) (m (true, false)) (m (true, true))
  cases role <;> cases layout <;>
    simp only [fullPool, axisSign, roleBias, layoutBias, interaction, if_true, if_false,
      Bool.false_eq_true] <;>
    linarith only [h00, h01, h10, h11]

def sameDiagonal (m : Table) : ℝ := (m (false, false) + m (true, true)) / 2

def oppositeDiagonal (m : Table) : ℝ := (m (false, true) + m (true, false)) / 2

def roleMirror (m : Table) (layout : Bool) : ℝ := (m (false, layout) + m (true, layout)) / 2

def layoutMirror (m : Table) (role : Bool) : ℝ := (m (role, false) + m (role, true)) / 2

theorem same_diagonal (m : Table) : sameDiagonal m = fullPool m + interaction m := by
  unfold sameDiagonal fullPool interaction
  ring

theorem opposite_diagonal (m : Table) : oppositeDiagonal m = fullPool m - interaction m := by
  unfold oppositeDiagonal fullPool interaction
  ring

theorem role_mirror_retains_layout (m : Table) (layout : Bool) :
    roleMirror m layout = fullPool m + axisSign layout * layoutBias m := by
  cases layout <;> simp [roleMirror, fullPool, layoutBias, axisSign] <;> ring

theorem layout_mirror_retains_role (m : Table) (role : Bool) :
    layoutMirror m role = fullPool m + axisSign role * roleBias m := by
  cases role <;> simp [layoutMirror, fullPool, roleBias, axisSign] <;> ring

theorem extrema_of_diagonals (m : Table) :
    min (sameDiagonal m) (oppositeDiagonal m) = fullPool m - |interaction m| ∧
    max (sameDiagonal m) (oppositeDiagonal m) = fullPool m + |interaction m| := by
  rw [same_diagonal, opposite_diagonal]
  by_cases h : 0 ≤ interaction m
  · rw [abs_of_nonneg h, min_eq_right (by linarith), max_eq_left (by linarith)]
    exact ⟨rfl, rfl⟩
  · have neg := lt_of_not_ge h
    rw [abs_of_neg neg, min_eq_left (by linarith), max_eq_right (by linarith)]
    exact ⟨by ring, by ring⟩

/-- Both two-view diagonals return a positive margin exactly under the strict interaction bound. -/
theorem both_diagonals_positive_iff (m : Table) :
    (0 < sameDiagonal m ∧ 0 < oppositeDiagonal m) ↔ |interaction m| < fullPool m := by
  rw [← lt_min_iff, (extrema_of_diagonals m).1, sub_pos]

/-- The boundary is a tie in the weaker diagonal and a double margin in the stronger. -/
theorem diagonal_boundary_ties (m : Table) (boundary : |interaction m| = fullPool m) :
    min (sameDiagonal m) (oppositeDiagonal m) = 0 ∧
    max (sameDiagonal m) (oppositeDiagonal m) = 2 * fullPool m := by
  rw [(extrema_of_diagonals m).1, (extrema_of_diagonals m).2, boundary]
  exact ⟨by ring, by ring⟩

theorem oversized_interaction_reverses_one_diagonal (m : Table)
    (positiveFull : 0 < fullPool m) (oversized : fullPool m < |interaction m|) :
    min (sameDiagonal m) (oppositeDiagonal m) < 0 ∧
    0 < max (sameDiagonal m) (oppositeDiagonal m) := by
  rw [(extrema_of_diagonals m).1, (extrema_of_diagonals m).2]
  exact ⟨sub_neg.mpr oversized, add_pos_of_pos_of_nonneg positiveFull (abs_nonneg _)⟩

private theorem missing_cell (first second : Cell) :
    ∃ unseen : Cell, unseen ≠ first ∧ unseen ≠ second := by
  have all : ∀ a b : Cell, ∃ c : Cell, c ≠ a ∧ c ≠ b := by decide
  exact all first second

private def spike (whereAt : Cell) (value : ℝ) : Table :=
  fun view => if view = whereAt then value else 0

private theorem spike_full_pool (c : Cell) (a : ℝ) : fullPool (spike c a) = a / 4 := by
  rcases c with ⟨role, layout⟩
  cases role <;> cases layout <;> simp [fullPool, spike]

/-- Any prescribed pair can see two identical zero margins while the full means have opposite signs. -/
theorem two_views_do_not_identify_full_sign (first second : Cell) :
    ∃ plus minus : Table, plus first = 0 ∧ minus first = 0 ∧ plus second = 0 ∧
      minus second = 0 ∧ fullPool plus = 1 ∧ fullPool minus = -1 := by
  obtain ⟨unseen, hFirst, hSecond⟩ := missing_cell first second
  refine ⟨spike unseen 4, spike unseen (-4), ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [spike, hFirst.symm]
  · simp [spike, hFirst.symm]
  · simp [spike, hSecond.symm]
  · simp [spike, hSecond.symm]
  · rw [spike_full_pool]; norm_num
  · rw [spike_full_pool]; norm_num

/-- Even selecting the second cell from the first margin cannot guarantee the full
strict sign on arbitrary tables. A fixed pair is the case of a constant selector. -/
theorem no_two_view_strict_detector (first : Cell) (selectSecond : ℝ → Cell)
    (predict : ℝ → ℝ → Bool) :
    ¬ ∀ m : Table, (predict (m first) (m (selectSecond (m first))) = true ↔ 0 < fullPool m) := by
  intro correct
  obtain ⟨plus, minus, pFirst, mFirst, pSecond, mSecond, pMean, mMean⟩ :=
    two_views_do_not_identify_full_sign first (selectSecond 0)
  have positive := correct plus
  have negative := correct minus
  rw [pFirst, pSecond, pMean] at positive
  rw [mFirst, mSecond, mMean] at negative
  exact (not_lt_of_ge (by norm_num : (-1 : ℝ) ≤ 0))
    (negative.mp (positive.mpr (by norm_num)))

end KAM.RoleLayoutPooling
