import KeyNormBinding
import Mathlib.Analysis.InnerProductSpace.LinearMap

/-!
An orientation-binding fixture with two independent local spaces.

The raw query and candidate keys are the same in all four orientation worlds.
The observed anchors encode the two independent orientation signs.
-/

noncomputable section

namespace KAM.LocalOrientationBinding

open scoped InnerProductSpace
open KAM.KeyNormBinding

def orientedCorrect (u v sq sk : Bool) : Bool :=
  correct (correct (correct u v) sq) sk

theorem oriented_correct_sign (u v sq sk : Bool) :
    cue (orientedCorrect u v sq sk) = cue u * cue v * cue sq * cue sk := by
  unfold orientedCorrect
  rw [correct_candidate_is_product, correct_candidate_is_product, correct_candidate_is_product]

theorem flip_query_orientation_flips_label (u v sq sk : Bool) :
    orientedCorrect u v (!sq) sk = !(orientedCorrect u v sq sk) := by
  cases u <;> cases v <;> cases sq <;> cases sk <;> decide

theorem flip_key_orientation_flips_label (u v sq sk : Bool) :
    orientedCorrect u v sq (!sk) = !(orientedCorrect u v sq sk) := by
  cases u <;> cases v <;> cases sq <;> cases sk <;> decide

/-- A fixed raw-only decision cannot succeed in both opposite orientations. -/
theorem raw_collision_opposite_labels {X : Type*} (decode : X → Bool) (raw : X)
    (u v sq sk : Bool) :
    ¬ (decode raw = orientedCorrect u v sq sk ∧ decode raw = orientedCorrect u v (!sq) sk) := by
  rintro ⟨a, b⟩
  rw [flip_query_orientation_flips_label] at b
  have impossible := a.symm.trans b
  revert impossible
  cases orientedCorrect u v sq sk <;> decide

def hit (choice answer : Bool) : ℕ := if choice = answer then 1 else 0

def orientationWins (choice u v : Bool) : ℕ :=
  (hit choice (orientedCorrect u v false false) + hit choice (orientedCorrect u v true false)) +
  (hit choice (orientedCorrect u v false true) + hit choice (orientedCorrect u v true true))

private theorem hit_complementary (choice label : Bool) :
    hit choice label + hit choice (!label) = 1 := by
  cases choice <;> cases label <;> decide

/-- The same raw observation in all four worlds forces exactly two correct
predictions for any deterministic binary selector. -/
theorem raw_only_two_of_four {X : Type*} (decode : X → Bool) (raw : X)
    (u v : Bool) : orientationWins (decode raw) u v = 2 := by
  have flip (sk : Bool) : orientedCorrect u v true sk = !(orientedCorrect u v false sk) :=
    flip_query_orientation_flips_label u v false sk
  unfold orientationWins
  rw [flip false, flip true, hit_complementary, hit_complementary]

/-- Revealing only the query-side sign still leaves a two-world collision
for each observed sign. -/
theorem query_anchor_only_one_per_visible_sign (choose : Bool → Bool) (u v sq : Bool) :
    hit (choose sq) (orientedCorrect u v sq false) +
    hit (choose sq) (orientedCorrect u v sq true) = 1 := by
  have flip : orientedCorrect u v sq true = !(orientedCorrect u v sq false) :=
    flip_key_orientation_flips_label u v sq false
  rw [flip, hit_complementary]

/-- Revealing only the key-side sign has the same residual ambiguity. -/
theorem key_anchor_only_one_per_visible_sign (choose : Bool → Bool) (u v sk : Bool) :
    hit (choose sk) (orientedCorrect u v false sk) +
    hit (choose sk) (orientedCorrect u v true sk) = 1 := by
  have flip : orientedCorrect u v true sk = !(orientedCorrect u v false sk) :=
    flip_query_orientation_flips_label u v false sk
  rw [flip, hit_complementary]

section Scores

variable {Q K : Type*} [NormedAddCommGroup Q] [InnerProductSpace ℝ Q]
  [NormedAddCommGroup K] [InnerProductSpace ℝ K]

def rawQuery (axis noise : Q) (u : Bool) : Q :=
  cue u • axis + noise

def rawKey (axis noise : K) (v a : Bool) : K :=
  (cue a * cue v) • axis + noise

def anchorScore (query queryAnchor : Q) (key keyAnchor : K) : ℝ :=
  ⟪query, queryAnchor⟫_ℝ * ⟪key, keyAnchor⟫_ℝ

/-- An orthogonal nuisance contributes zero to the observed local anchor dot. -/
theorem local_anchor_inner (axis noise : Q) (signal orientation : ℝ)
    (unitLength : ‖axis‖ = 1) (noiseOrthogonal : ⟪noise, axis⟫_ℝ = 0) :
    ⟪signal • axis + noise, orientation • axis⟫_ℝ = signal * orientation := by
  simp only [inner_add_left, real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq,
    unitLength, noiseOrthogonal, one_pow, mul_one, mul_zero, add_zero]
  ring

def orientedScore (queryAxis queryNoise : Q) (keyAxis : K) (keyNoise : Bool → K)
    (u v sq sk a : Bool) : ℝ :=
  anchorScore (rawQuery queryAxis queryNoise u) (cue sq • queryAxis)
    (rawKey keyAxis (keyNoise a) v a) (cue sk • keyAxis)

/-- The two locally observed anchor dots multiply to the product of cue,
orientation, and candidate signs. -/
theorem observed_anchor_score_exact (queryAxis queryNoise : Q) (keyAxis : K)
    (keyNoise : Bool → K) (u v sq sk a : Bool)
    (queryUnit : ‖queryAxis‖ = 1) (keyUnit : ‖keyAxis‖ = 1)
    (queryOrthogonal : ⟪queryNoise, queryAxis⟫_ℝ = 0)
    (keyOrthogonal : ∀ a, ⟪keyNoise a, keyAxis⟫_ℝ = 0) :
    orientedScore queryAxis queryNoise keyAxis keyNoise u v sq sk a =
      (cue u * cue v * cue sq * cue sk) * cue a := by
  unfold orientedScore anchorScore rawQuery rawKey
  rw [local_anchor_inner queryAxis queryNoise _ _ queryUnit queryOrthogonal,
      local_anchor_inner keyAxis (keyNoise a) _ _ keyUnit (keyOrthogonal a)]
  ring

/-- Both visible anchors resolve every world, with score +1 for the correct
candidate and score -1 for its opposite. -/
theorem observed_anchors_exact_correct_and_wrong (queryAxis queryNoise : Q) (keyAxis : K)
    (keyNoise : Bool → K) (u v sq sk : Bool)
    (queryUnit : ‖queryAxis‖ = 1) (keyUnit : ‖keyAxis‖ = 1)
    (queryOrthogonal : ⟪queryNoise, queryAxis⟫_ℝ = 0)
    (keyOrthogonal : ∀ a, ⟪keyNoise a, keyAxis⟫_ℝ = 0) :
    orientedScore queryAxis queryNoise keyAxis keyNoise u v sq sk (orientedCorrect u v sq sk) = 1 ∧
    orientedScore queryAxis queryNoise keyAxis keyNoise u v sq sk (!(orientedCorrect u v sq sk)) = -1 := by
  have formula (a : Bool) := observed_anchor_score_exact queryAxis queryNoise keyAxis keyNoise
    u v sq sk a queryUnit keyUnit queryOrthogonal keyOrthogonal
  rw [formula, formula, ← oriented_correct_sign]
  cases orientedCorrect u v sq sk <;> norm_num [cue]

theorem observed_anchors_strict_ranking (queryAxis queryNoise : Q) (keyAxis : K)
    (keyNoise : Bool → K) (u v sq sk : Bool)
    (queryUnit : ‖queryAxis‖ = 1) (keyUnit : ‖keyAxis‖ = 1)
    (queryOrthogonal : ⟪queryNoise, queryAxis⟫_ℝ = 0)
    (keyOrthogonal : ∀ a, ⟪keyNoise a, keyAxis⟫_ℝ = 0) :
    orientedScore queryAxis queryNoise keyAxis keyNoise u v sq sk (!(orientedCorrect u v sq sk)) <
      orientedScore queryAxis queryNoise keyAxis keyNoise u v sq sk (orientedCorrect u v sq sk) := by
  obtain ⟨yes, no⟩ := observed_anchors_exact_correct_and_wrong queryAxis queryNoise keyAxis keyNoise
    u v sq sk queryUnit keyUnit queryOrthogonal keyOrthogonal
  rw [yes, no]
  norm_num

/-- Independent common isometries on query and key sides preserve the score.
The two isometries may have different codomains. -/
theorem observed_anchor_score_invariant
    {Q' K' : Type*} [NormedAddCommGroup Q'] [InnerProductSpace ℝ Q']
    [NormedAddCommGroup K'] [InnerProductSpace ℝ K']
    (queryMap : Q →ₗᵢ[ℝ] Q') (keyMap : K →ₗᵢ[ℝ] K')
    (query queryAnchor : Q) (key keyAnchor : K) :
    anchorScore (queryMap query) (queryMap queryAnchor) (keyMap key) (keyMap keyAnchor) =
      anchorScore query queryAnchor key keyAnchor := by
  unfold anchorScore
  rw [queryMap.inner_map_map, keyMap.inner_map_map]

end Scores

end KAM.LocalOrientationBinding
