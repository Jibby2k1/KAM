import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.TwinBiasError

noncomputable section

variable {Key : Type*}

def halfGap (first second : Key → ℝ) (a b : Key) : ℝ :=
  (first a - second a - (first b - second b)) / 2

def centerError (first second estimate : Key → ℝ) (key : Key) : ℝ :=
  (first key + second key) / 2 - estimate key

def adjustedMargin (score estimate : Key → ℝ) (winner loser : Key) : ℝ :=
  (score winner - estimate winner) - (score loser - estimate loser)

theorem first_margin (first second estimate : Key → ℝ) (a b : Key) :
    adjustedMargin first estimate a b =
      halfGap first second a b + (centerError first second estimate a - centerError first second estimate b) := by
  unfold adjustedMargin halfGap centerError
  ring

theorem second_margin (first second estimate : Key → ℝ) (a b : Key) :
    adjustedMargin second estimate b a =
      halfGap first second a b - (centerError first second estimate a - centerError first second estimate b) := by
  unfold adjustedMargin halfGap centerError
  ring

theorem exact_pair_floor (first second estimate : Key → ℝ) (a b : Key) :
    min (adjustedMargin first estimate a b) (adjustedMargin second estimate b a) =
      halfGap first second a b -
        |centerError first second estimate a - centerError first second estimate b| := by
  rw [first_margin first second, second_margin first second]
  by_cases h : 0 ≤ centerError first second estimate a - centerError first second estimate b
  · rw [abs_of_nonneg h, min_eq_right]
    linarith
  · rw [abs_of_nonpos (le_of_not_ge h), min_eq_left]
    · ring
    · linarith

theorem floor_iff (first second estimate : Key → ℝ) (a b : Key) (floor : ℝ) :
    (floor ≤ adjustedMargin first estimate a b ∧ floor ≤ adjustedMargin second estimate b a) ↔
      floor + |centerError first second estimate a - centerError first second estimate b| ≤
        halfGap first second a b := by
  rw [← le_min_iff, exact_pair_floor first second estimate]
  constructor <;> intro h <;> linarith

theorem strict_iff (first second estimate : Key → ℝ) (a b : Key) :
    (0 < adjustedMargin first estimate a b ∧ 0 < adjustedMargin second estimate b a) ↔
      |centerError first second estimate a - centerError first second estimate b| <
        halfGap first second a b := by
  rw [← lt_min_iff, exact_pair_floor first second estimate]
  constructor <;> intro h <;> linarith

theorem error_contrast_of_absolute_bound (error : Key → ℝ) (a b : Key) (ε : ℝ)
    (ha : |error a| ≤ ε) (hb : |error b| ≤ ε) : |error a - error b| ≤ 2 * ε := by
  obtain ⟨hal, hau⟩ := abs_le.mp ha
  obtain ⟨hbl, hbu⟩ := abs_le.mp hb
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem error_contrast_of_interval (error : Key → ℝ) (a b : Key) (lower upper : ℝ)
    (ha : lower ≤ error a ∧ error a ≤ upper) (hb : lower ≤ error b ∧ error b ≤ upper) :
    |error a - error b| ≤ upper - lower := by
  exact abs_le.mpr ⟨by linarith [ha.1, hb.2], by linarith [ha.2, hb.1]⟩

theorem strict_from_oscillation (first second estimate : Key → ℝ)
    (exclusive : Key → Key → Prop) (lower upper : ℝ)
    (herror : ∀ key, lower ≤ centerError first second estimate key ∧ centerError first second estimate key ≤ upper)
    (hgap : ∀ a b, exclusive a b → upper - lower < halfGap first second a b) :
    ∀ a b, exclusive a b → 0 < adjustedMargin first estimate a b ∧ 0 < adjustedMargin second estimate b a := by
  intro a b hab
  apply (strict_iff first second estimate a b).mpr
  exact lt_of_le_of_lt (error_contrast_of_interval _ a b lower upper (herror a) (herror b)) (hgap a b hab)

theorem constant_in_estimate_cancels (score estimate : Key → ℝ) (a b : Key) (shift : ℝ) :
    adjustedMargin score (fun k => estimate k + shift) a b = adjustedMargin score estimate a b := by
  unfold adjustedMargin
  ring

theorem midpoint_shift_bounds (error : Key → ℝ) (lower upper : ℝ)
    (h : ∀ k, lower ≤ error k ∧ error k ≤ upper) :
    ∀ k, |error k - (lower + upper) / 2| ≤ (upper - lower) / 2 := by
  intro k
  exact abs_le.mpr ⟨by linarith [(h k).1], by linarith [(h k).2]⟩

theorem attained_interval_optimal_gauge (error : Key → ℝ) (lower upper ρ : ℝ)
    (h : ∀ k, lower ≤ error k ∧ error k ≤ upper)
    (hl : ∃ k, error k = lower) (hu : ∃ k, error k = upper) :
    (∃ shift : ℝ, ∀ k, |error k - shift| ≤ ρ) ↔ (upper - lower) / 2 ≤ ρ := by
  constructor
  · rintro ⟨shift, hs⟩
    obtain ⟨lo, hlo⟩ := hl
    obtain ⟨hi, hhi⟩ := hu
    have a := (abs_le.mp (hs lo)).1
    have b := (abs_le.mp (hs hi)).2
    rw [hlo] at a
    rw [hhi] at b
    linarith
  · intro hh
    exact ⟨(lower + upper) / 2, fun k => le_trans (midpoint_shift_bounds error lower upper h k) hh⟩

theorem sharp_uniform_penalty (m ε : ℝ) (hε : 0 ≤ ε) :
    let first : Bool → ℝ := fun k => if k then m else 0
    let second : Bool → ℝ := fun k => if k then -m else 0
    let estimate : Bool → ℝ := fun k => if k then ε else -ε
    min (adjustedMargin first estimate true false) (adjustedMargin second estimate false true) =
      m - 2 * ε := by
  dsimp only
  rw [exact_pair_floor]
  change (m - -m - (0 - 0)) / 2 - |(m + -m) / 2 - ε - ((0 + 0) / 2 - -ε)| = m - 2 * ε
  have h : |(m + -m) / 2 - ε - ((0 + 0) / 2 - -ε)| = 2 * ε := by
    rw [abs_of_nonpos (by linarith)]
    ring
  rw [h]
  ring

end

end KAM.TwinBiasError
