import KeyNormBinding
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Two-candidate paired role decisions.

The two distinct identities occupy two Boolean slots. The canonical gold
bit records which mention is the subject in the fixed typed relation. A
role-oriented score represents one canonical direction and explicitly
complements its raw gap for the opposite role. Per-view common score shifts
are immaterial.
-/

noncomputable section

namespace KAM.FewRelPairedRoleInvariance

open KAM.KeyNormBinding (cue)

def pairGap (scores : Bool → ℝ) : ℝ := scores true - scores false

def pairMargin (scores : Bool → ℝ) (gold : Bool) : ℝ :=
  scores gold - scores (!gold)

def signedMargin (gap : ℝ) (gold : Bool) : ℝ := cue gold * gap

def maybeFlip (flip slot : Bool) : Bool := if flip then !slot else slot

def gapAfterFlip (flip : Bool) (gap : ℝ) : ℝ := if flip then -gap else gap

def viewAnswer (canonicalGold swapped objectRole : Bool) : Bool :=
  maybeFlip swapped (maybeFlip objectRole canonicalGold)

def viewGap (canonicalGap : ℝ) (swapped objectRole : Bool) : ℝ :=
  gapAfterFlip swapped (gapAfterFlip objectRole canonicalGap)

theorem opposite_slots_distinct (slot : Bool) : slot ≠ !slot := by
  cases slot <;> decide

theorem score_margin_eq_signed_gap (scores : Bool → ℝ) (gold : Bool) :
    pairMargin scores gold = signedMargin (pairGap scores) gold := by
  cases gold
  · simp only [pairMargin, signedMargin, pairGap, cue, Bool.not_false]
    ring
  · simp [pairMargin, signedMargin, pairGap, cue]

/-- Permuting both the identity-indexed scores and the gold slot preserves
the score of the correct candidate minus that of its unique alternative. -/
theorem candidate_swap_preserves_margin (scores : Bool → ℝ) (gold : Bool) :
    pairMargin (fun slot => scores (!slot)) (!gold) = pairMargin scores gold := by
  simp [pairMargin]

/-- Flipping the target label negates its signed margin at a fixed raw gap. -/
theorem fixed_gap_complement_negates_margin (gap : ℝ) (gold : Bool) :
    signedMargin gap (!gold) = -signedMargin gap gold := by
  cases gold <;> simp [signedMargin, cue]

/-- Flipping both the raw gap and label preserves the signed margin. -/
theorem signed_margin_flip_invariant (gap : ℝ) (gold flip : Bool) :
    signedMargin (gapAfterFlip flip gap) (maybeFlip flip gold) = signedMargin gap gold := by
  cases flip
  · rfl
  · cases gold <;> simp [gapAfterFlip, maybeFlip, signedMargin, cue]

/-- For complementary role scores, an arbitrary common offset is allowed.
Only the raw two-candidate gap is required to negate. -/
theorem role_complement_preserves_margin (subjectScores objectScores : Bool → ℝ) (subjectGold : Bool)
    (complementaryGap : pairGap objectScores = -pairGap subjectScores) :
    pairMargin objectScores (!subjectGold) = pairMargin subjectScores subjectGold := by
  rw [score_margin_eq_signed_gap, score_margin_eq_signed_gap, complementaryGap]
  exact signed_margin_flip_invariant (pairGap subjectScores) subjectGold true

theorem role_and_layout_view_margin (canonicalGap : ℝ) (canonicalGold swapped objectRole : Bool) :
    signedMargin (viewGap canonicalGap swapped objectRole) (viewAnswer canonicalGold swapped objectRole) =
      signedMargin canonicalGap canonicalGold := by
  unfold viewGap viewAnswer
  rw [signed_margin_flip_invariant, signed_margin_flip_invariant]

/-- Once the score is oriented from a shared sentence gap, all four strict
role/layout decisions are one canonical orientation check for that sentence. -/
theorem all_views_strict_iff_canonical (canonicalGap : ℝ) (canonicalGold : Bool)
    (realizedGap : Bool → Bool → ℝ)
    (equivariant : ∀ swapped objectRole, realizedGap swapped objectRole = viewGap canonicalGap swapped objectRole) :
    (∀ swapped objectRole, 0 < signedMargin (realizedGap swapped objectRole)
      (viewAnswer canonicalGold swapped objectRole)) ↔ 0 < signedMargin canonicalGap canonicalGold := by
  constructor
  · intro strict
    have first := strict false false
    rwa [equivariant false false, role_and_layout_view_margin] at first
  · intro strict swapped objectRole
    rwa [equivariant swapped objectRole, role_and_layout_view_margin]

/-- Applying the same typed-role and layout change to two source orientations
preserves their opposition. -/
theorem opposite_answers_remain_opposite (canonicalGold swapped objectRole : Bool) :
    viewAnswer (!canonicalGold) swapped objectRole = !(viewAnswer canonicalGold swapped objectRole) := by
  cases canonicalGold <;> cases swapped <;> cases objectRole <;> decide

/-- Two sources with identical allowed static features and opposite required
directions cannot both receive positive margins from a deterministic policy. -/
theorem equal_static_features_no_strict_pair {X : Type*} (policy : X → ℝ)
    (left right : X) (leftGold rightGold : Bool)
    (matchedFeatures : left = right) (oppositeGold : rightGold = !leftGold) :
    ¬ (0 < signedMargin (policy left) leftGold ∧ 0 < signedMargin (policy right) rightGold) := by
  rw [← matchedFeatures, oppositeGold, fixed_gap_complement_negates_margin]
  rintro ⟨first, second⟩
  linarith only [first, second]

/-- A collision in the canonical view already prevents strict correctness
on every view of both sources, without assuming policy equivariance. -/
theorem static_canonical_collision_blocks_all_views {X : Type*} (policy : X → ℝ)
    (left right : Bool → Bool → X) (leftGold rightGold : Bool)
    (matchedCanonical : left false false = right false false) (oppositeGold : rightGold = !leftGold) :
    ¬ ((∀ swapped objectRole, 0 < signedMargin (policy (left swapped objectRole))
          (viewAnswer leftGold swapped objectRole)) ∧
       (∀ swapped objectRole, 0 < signedMargin (policy (right swapped objectRole))
          (viewAnswer rightGold swapped objectRole))) := by
  rintro ⟨leftAll, rightAll⟩
  exact equal_static_features_no_strict_pair policy _ _ leftGold rightGold
    matchedCanonical oppositeGold ⟨leftAll false false, rightAll false false⟩

/-- On a panel whose source pairs all satisfy the static matching premise,
the count of strictly correct pairs is exactly zero. -/
theorem static_matched_panel_has_zero_strict_pairs {P X : Type*}
    (panel : Finset P) (policy : X → ℝ) (left right : P → X) (leftGold rightGold : P → Bool)
    (matched : ∀ p ∈ panel, left p = right p)
    (opposite : ∀ p ∈ panel, rightGold p = !(leftGold p)) :
    (panel.filter fun p => 0 < signedMargin (policy (left p)) (leftGold p) ∧
      0 < signedMargin (policy (right p)) (rightGold p)).card = 0 := by
  apply Finset.card_eq_zero.mpr
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro p admitted
  obtain ⟨inPanel, pairCorrect⟩ := Finset.mem_filter.mp admitted
  exact equal_static_features_no_strict_pair policy (left p) (right p) (leftGold p) (rightGold p)
    (matched p inPanel) (opposite p inPanel) pairCorrect

/-- Keeping slot scores fixed under a label flip can reverse the signed
margin, so category labels alone do not give score equivariance. -/
theorem untransformed_scores_can_reverse_margin :
    let scores : Bool → ℝ := fun slot => if slot then 1 else 0
    pairMargin scores true = 1 ∧ pairMargin scores false = -1 := by
  norm_num [pairMargin]

end KAM.FewRelPairedRoleInvariance
