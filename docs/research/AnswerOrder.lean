import Mathlib.Data.Real.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith

/-!
### Evidence margins and single-presentation calibration

Let a and b be B-minus-A scores with the correct answer in slots A and B,
respectively. The pair center is (a+b)/2 and the signed half-gap is (b-a)/2.
For one additive calibration offset, exact comparisons characterize when both
presentations are correct.
-/

namespace KAM.AnswerOrder

open scoped InnerProductSpace

theorem centered_pair_scores (a b offset : ℝ) :
    a - offset = ((a + b) / 2 - offset) - (b - a) / 2 ∧
    b - offset = ((a + b) / 2 - offset) + (b - a) / 2 := by
  constructor <;> linarith

/-- Mirrored scoring cancels any common preference for one answer slot. -/
theorem mirrored_offset_invariant (a b offset : ℝ) :
    (b - offset) - (a - offset) = b - a := by linarith

/-- Both individual decisions are strict exactly when the calibration error is below the half-gap. -/
theorem both_orders_iff_center_error_bound (a b offset : ℝ) :
    a - offset < 0 ∧ 0 < b - offset ↔ |(a + b) / 2 - offset| < (b - a) / 2 := by
  rw [abs_lt]
  constructor
  · intro h
    constructor <;> linarith [h.1, h.2]
  · intro h
    constructor <;> linarith [h.1, h.2]

/-- Some shared offset gives both correct decisions exactly when the mirrored score is positive. -/
theorem both_orders_possible_iff_mirrored (a b : ℝ) :
    (∃ offset : ℝ, a - offset < 0 ∧ 0 < b - offset) ↔ 0 < b - a := by
  constructor
  · rintro ⟨offset, left, right⟩
    linarith
  · intro h
    refine ⟨(a+b)/2, ?_, ?_⟩ <;> linarith

/-- A fixed offset for multiple pairs must lie in the intersection of every open score gap. -/
theorem shared_offset_separation {I : Type*} (a b : I → ℝ) :
    (∃ offset : ℝ, ∀ i, a i - offset < 0 ∧ 0 < b i - offset) ↔
      (∃ offset : ℝ, ∀ i, a i < offset ∧ offset < b i) := by
  simp only [sub_neg, sub_pos]

/-- Perfect mirrored accuracy may coexist with incompatible calibration offsets. -/
theorem positive_mirrors_can_conflict :
    ∃ a b : Bool → ℝ, (∀ i, 0 < b i - a i) ∧
      ¬ (∃ offset : ℝ, ∀ i, a i - offset < 0 ∧ 0 < b i - offset) := by
  refine ⟨(fun i => if i then 2 else 0), (fun i => if i then 3 else 1), ?_, ?_⟩
  · intro i
    cases i <;> norm_num
  · rintro ⟨offset, good⟩
    have h₀ := (good false).2
    have h₁ := (good true).1
    simp only [Bool.false_eq_true, if_false] at h₀
    simp only [if_true] at h₁
    linarith

/-- A common positive affine calibration preserves the mirrored ordering. -/
theorem positive_affine_preserves_mirror (a b scale offset : ℝ) (positive : 0 < scale) :
    scale * a + offset < scale * b + offset ↔ a < b := by
  constructor
  · intro result
    by_contra h
    have agree : scale * b ≤ scale * a := mul_le_mul_of_nonneg_left (le_of_not_gt h) positive.le
    linarith
  · intro h
    have agree : scale * a < scale * b := mul_lt_mul_of_pos_left h positive
    linarith

/-- Replacing each margin with its hard choice can merge two opposite mirrored rankings. -/
theorem hard_choices_can_erase_mirror :
    ∃ a b c d : ℝ, 0 < a ∧ 0 < b ∧ 0 < c ∧ 0 < d ∧ a < b ∧ d < c := by
  exact ⟨1, 2, 2, 1, by norm_num⟩

/-- Comparing two independently scored candidates reverses the margin under a swap. -/
theorem pointwise_swap_reverses_margin (left right : ℝ) :
    right - left = -(left - right) := by linarith

/-- A shared score offset does not affect the independent-candidate margin. -/
theorem pointwise_shared_offset_cancels (left right offset : ℝ) :
    (left + offset) - (right + offset) = left - right := by linarith

/-- If the readout is orthogonal to a captured nuisance component, only its
    unseen residual can shift the order center. -/
theorem order_center_from_residual {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (weight center captured : E) (orthogonal : ⟪weight, captured⟫_ℝ = 0) :
    |⟪weight, center⟫_ℝ| ≤ ‖weight‖ * ‖center - captured‖ := by
  have same : ⟪weight, center - captured⟫_ℝ = ⟪weight, center⟫_ℝ := by
    simp only [inner_sub_right, orthogonal, sub_zero]
  simpa only [same] using abs_real_inner_le_norm weight (center - captured)

/-- Errors in the two slots add in the worst case and then halve under pooling. -/
theorem mirrored_half_gap_error (a b estimateA estimateB errorA errorB : ℝ)
    (boundA : |a - estimateA| ≤ errorA) (boundB : |b - estimateB| ≤ errorB) :
    |(b - a) / 2 - (estimateB - estimateA) / 2| ≤ (errorA + errorB) / 2 := by
  rw [abs_le] at boundA boundB ⊢
  constructor <;> linarith [boundA.1, boundA.2, boundB.1, boundB.2]

/-- A pooled estimate with absolute margin above a valid error bound has the
    same strict sign as the reference. -/
theorem mirrored_half_gap_sign (reference estimate error : ℝ)
    (bound : |reference - estimate| ≤ error) (margin : error < |estimate|) :
    (0 < reference ↔ 0 < estimate) ∧ (reference < 0 ↔ estimate < 0) := by
  rw [abs_le] at bound
  by_cases nonnegative : 0 ≤ estimate
  · rw [abs_of_nonneg nonnegative] at margin
    have positive : 0 < reference := by linarith [bound.1]
    have epos : 0 < estimate := by linarith [bound.1, bound.2]
    simpa only [positive, epos, not_lt_of_ge positive.le, not_lt_of_ge epos.le] using And.intro True.intro True.intro
  · have eneg : estimate < 0 := lt_of_not_ge nonnegative
    rw [abs_of_neg eneg] at margin
    have negative : reference < 0 := by linarith [bound.2]
    simpa only [negative, eneg, not_lt_of_ge negative.le, not_lt_of_ge eneg.le] using And.intro True.intro True.intro

/-- The positive-decision guard is sharp given only a scalar error bound. -/
theorem positive_decision_guard_sharp (estimate error : ℝ) (nonnegative : 0 ≤ error) :
    (∀ reference : ℝ, |reference - estimate| ≤ error → 0 < reference) ↔ error < estimate := by
  constructor
  · intro all
    have bound : |estimate - error - estimate| ≤ error := by
      rw [abs_le]
      constructor <;> linarith
    exact sub_pos.mp (all (estimate - error) bound)
  · intro below reference bound
    rw [abs_le] at bound
    linarith [bound.1]

/-- Two distinct approximate margins can agree in the wrong direction even
    when both are within an arbitrarily small positive error bound. -/
theorem bounded_readers_can_agree_on_wrong_sign (error : ℝ) (positive : 0 < error) :
    ∃ reference first second : ℝ, 0 < reference ∧ first < 0 ∧ second < 0 ∧ first ≠ second ∧
      |reference - first| ≤ error ∧ |reference - second| ≤ error := by
  refine ⟨error/4, -error/4, -error/2, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · linarith
  · linarith
  · linarith
  · linarith
  · rw [abs_le]
    constructor <;> linarith
  · rw [abs_le]
    constructor <;> linarith

/-- A shared shift gives a strict wrong positive choice exactly between these breakpoints. -/
theorem wrong_positive_prior_interval (reference shared copied shift : ℝ) :
    (reference+shift < 0 ∧ 0 < shared+shift ∧ 0 < copied+shift) ↔
      max (-shared) (-copied) < shift ∧ shift < -reference := by
  simp only [max_lt_iff]
  constructor
  · rintro ⟨r,a,b⟩
    exact ⟨⟨by linarith, by linarith⟩,by linarith⟩
  · rintro ⟨⟨a,b⟩,r⟩
    exact ⟨by linarith,by linarith,by linarith⟩

/-- The strict wrong negative choice has the converse open interval. -/
theorem wrong_negative_prior_interval (reference shared copied shift : ℝ) :
    (0 < reference+shift ∧ shared+shift < 0 ∧ copied+shift < 0) ↔
      -reference < shift ∧ shift < min (-shared) (-copied) := by
  simp only [lt_min_iff]
  constructor <;> rintro ⟨a,b,c⟩ <;>
    exact ⟨by linarith, by linarith, by linarith⟩

end KAM.AnswerOrder
