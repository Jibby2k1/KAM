import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
A two-cue binding fixture, controlled by where the information is placed.

The two cues and two candidate indices take signs in {-1,+1}. The correct
candidate is the product sign. In the key-only family the query is constant,
and the first cue adds the same key vector to both candidates.
-/

noncomputable section

namespace KAM.KeyNormBinding

def cue : Bool → ℝ
  | false => -1
  | true => 1

def correct (u v : Bool) : Bool := u == v

def pairDot (q key : ℝ × ℝ) : ℝ :=
  q.1 * key.1 + q.2 * key.2

def euclideanNorm (key : ℝ × ℝ) : ℝ :=
  Real.sqrt (key.1 ^ 2 + key.2 ^ 2)

def cosine (q key : ℝ × ℝ) : ℝ :=
  pairDot q key / (euclideanNorm q * euclideanNorm key)

def strictWin (score : Bool → Bool → Bool → ℝ) (u v : Bool) : Prop :=
  score u v (!(correct u v)) < score u v (correct u v)

theorem correct_candidate_is_product (u v : Bool) :
    cue (correct u v) = cue u * cue v := by
  cases u <;> cases v <;> norm_num [correct, cue]

/-- With a common positive key norm, cosine preserves every raw comparison. -/
theorem equal_positive_key_norm_preserves_order (q a b : ℝ × ℝ)
    (qNonzero : 0 < euclideanNorm q) (aNonzero : 0 < euclideanNorm a)
    (sameNorm : euclideanNorm a = euclideanNorm b) :
    cosine q a < cosine q b ↔ pairDot q a < pairDot q b := by
  unfold cosine
  rw [← sameNorm]
  exact div_lt_div_iff_of_pos_right (mul_pos qNonzero aNonzero)

/-- Add the first cue along one direction shared by both candidate keys.
The pair's offsets may otherwise depend freely on the second cue. -/
def commonSlopeKeys (direction : ℝ × ℝ) (offset : Bool → Bool → ℝ × ℝ)
    (u v a : Bool) : ℝ × ℝ :=
  ((offset v a).1 + cue u * direction.1, (offset v a).2 + cue u * direction.2)

def commonSlopeRaw (q direction : ℝ × ℝ) (offset : Bool → Bool → ℝ × ℝ)
    (u v a : Bool) : ℝ :=
  pairDot q (commonSlopeKeys direction offset u v a)

/-- The first cue cancels from the fixed-query raw candidate margin. -/
theorem shared_slope_raw_margin_only_second_cue (q direction : ℝ × ℝ)
    (offset : Bool → Bool → ℝ × ℝ) (u v : Bool) :
    commonSlopeRaw q direction offset u v true - commonSlopeRaw q direction offset u v false =
      pairDot q (offset v true) - pairDot q (offset v false) := by
  simp only [commonSlopeRaw, commonSlopeKeys, pairDot]
  ring

/-- At a fixed second cue the raw margin cannot win both strict decisions. -/
theorem shared_slope_raw_at_most_one_per_second_cue (q direction : ℝ × ℝ)
    (offset : Bool → Bool → ℝ × ℝ) (v : Bool) :
    ¬ (strictWin (commonSlopeRaw q direction offset) false v ∧
       strictWin (commonSlopeRaw q direction offset) true v) := by
  rintro ⟨first, second⟩
  have lower := shared_slope_raw_margin_only_second_cue q direction offset false v
  have upper := shared_slope_raw_margin_only_second_cue q direction offset true v
  cases v <;> simp [strictWin, correct] at first second <;> linarith

def winsAtSecond (score : Bool → Bool → Bool → ℝ) (v : Bool) : ℕ := by
  classical
  exact (if strictWin score false v then 1 else 0) +
    (if strictWin score true v then 1 else 0)

def strictQuartetWins (score : Bool → Bool → Bool → ℝ) : ℕ :=
  winsAtSecond score false + winsAtSecond score true

/-- The shared-slope key-only raw family cannot solve a strict quartet. -/
theorem shared_slope_raw_wins_at_most_two (q direction : ℝ × ℝ)
    (offset : Bool → Bool → ℝ × ℝ) :
    strictQuartetWins (commonSlopeRaw q direction offset) ≤ 2 := by
  classical
  let scores := commonSlopeRaw q direction offset
  have atMost (v : Bool) : winsAtSecond scores v ≤ 1 := by
    by_cases first : strictWin scores false v
    · have second : ¬ strictWin scores true v := fun h =>
        shared_slope_raw_at_most_one_per_second_cue q direction offset v ⟨first, h⟩
      simp [winsAtSecond, first, second]
    · by_cases second : strictWin scores true v <;> simp [winsAtSecond, first, second]
  exact Nat.add_le_add (atMost false) (atMost true)

/-- A constant choice attains the two-win ceiling for the raw family. -/
theorem shared_slope_raw_two_win_witness :
    strictQuartetWins (commonSlopeRaw (1, 0) (0, 0)
      (fun _ a => (if a then 1 else 0, 0))) = 2 := by
  classical
  norm_num [strictQuartetWins, winsAtSecond, strictWin, correct, commonSlopeRaw, commonSlopeKeys, pairDot]

/-- Fixed unit query and a key affine in the cues for each fixed candidate sign. -/
def keyOnlyAffine (u v candidate : ℝ) : ℝ × ℝ :=
  (1, u - candidate * v)

theorem key_only_construction_has_shared_affine_slope (u v a : Bool) :
    keyOnlyAffine (cue u) (cue v) (cue a) =
      commonSlopeKeys (0, 1) (fun v a => (1, -(cue a * cue v))) u v a := by
  apply Prod.ext
  · simp [keyOnlyAffine, commonSlopeKeys]
  · simp only [keyOnlyAffine, commonSlopeKeys, mul_one]
    ring

theorem key_only_raw_scores_tie (u v a : ℝ) : pairDot (1, 0) (keyOnlyAffine u v a) = 1 := by
  simp [pairDot, keyOnlyAffine]

/-- The key norm converts a raw tie into a quadratic comparison. -/
theorem key_only_cosine_score (u v a : ℝ) :
    cosine (1, 0) (keyOnlyAffine u v a) = 1 / Real.sqrt (1 + (u - a * v)^2) := by
  simp [cosine, pairDot, euclideanNorm, keyOnlyAffine]

def keyOnlyCosine (u v a : Bool) : ℝ :=
  cosine (1, 0) (keyOnlyAffine (cue u) (cue v) (cue a))

theorem key_only_cosine_exact_scores (u v : Bool) :
    keyOnlyCosine u v (correct u v) = 1 ∧ keyOnlyCosine u v (!(correct u v)) = 1 / Real.sqrt 5 := by
  cases u <;> cases v <;> norm_num [keyOnlyCosine, correct, cue, key_only_cosine_score]

theorem key_only_cosine_solves_quartet :
    ∀ u v : Bool, strictWin keyOnlyCosine u v := by
  intro u v
  obtain ⟨yes, no⟩ := key_only_cosine_exact_scores u v
  unfold strictWin
  rw [yes, no]
  have sqrtAbove : 1 < Real.sqrt 5 := by
    simpa using Real.sqrt_lt_sqrt (by norm_num : (0 : ℝ) ≤ 1) (by norm_num : (1 : ℝ) < 5)
  exact (div_lt_one (lt_trans zero_lt_one sqrtAbove)).mpr sqrtAbove

def splitRaw (u v a : Bool) : ℝ :=
  pairDot (cue u, 0) (cue a * cue v, 0)

theorem split_raw_exact_scores (u v : Bool) :
    splitRaw u v (correct u v) = 1 ∧ splitRaw u v (!(correct u v)) = -1 := by
  cases u <;> cases v <;> norm_num [splitRaw, pairDot, correct, cue]

/-- The raw dot product already solves the quartet with the cues split. -/
theorem split_raw_solves_quartet :
    ∀ u v : Bool, strictWin splitRaw u v := by
  intro u v
  obtain ⟨yes, no⟩ := split_raw_exact_scores u v
  simp [strictWin, yes, no]

end KAM.KeyNormBinding
