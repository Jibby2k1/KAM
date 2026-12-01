import LocalOrientationBinding
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Perturbation certificates for the product of independently observed anchor dots.

All four original vectors and both candidate keys are fixed real vectors.
Additive errors may perturb the observed vectors, anchors, and keys.
-/

noncomputable section

namespace KAM.AnchorMarginStability

open scoped InnerProductSpace
open KAM.LocalOrientationBinding (anchorScore)

section InnerBudget

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def dotErrorBudget (x y errorX errorY : E) : ℝ :=
  ‖errorX‖ * ‖y‖ + ‖x‖ * ‖errorY‖ + ‖errorX‖ * ‖errorY‖

/-- The exact bilinear change contains both first-order terms and their product. -/
theorem inner_perturbation_exact (x y errorX errorY : E) :
    ⟪x + errorX, y + errorY⟫_ℝ - ⟪x, y⟫_ℝ =
      ⟪errorX, y⟫_ℝ + ⟪x, errorY⟫_ℝ + ⟪errorX, errorY⟫_ℝ := by
  simp only [inner_add_left, inner_add_right]
  ring

/-- A norm budget for simultaneous perturbations of both arguments. -/
theorem inner_perturbation_bound (x y errorX errorY : E) :
    |⟪x + errorX, y + errorY⟫_ℝ - ⟪x, y⟫_ℝ| ≤ dotErrorBudget x y errorX errorY := by
  rw [inner_perturbation_exact]
  calc
    _ ≤ |⟪errorX, y⟫_ℝ + ⟪x, errorY⟫_ℝ| + |⟪errorX, errorY⟫_ℝ| := abs_add_le _ _
    _ ≤ |⟪errorX, y⟫_ℝ| + |⟪x, errorY⟫_ℝ| + |⟪errorX, errorY⟫_ℝ| :=
      add_le_add_right (abs_add_le _ _) _
    _ ≤ _ := add_le_add (add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _))
      (abs_real_inner_le_norm _ _)

/-- Forming the key difference before budgeting retains shared-error cancellation. -/
theorem key_difference_perturbation_bound (plus minus anchor errPlus errMinus errAnchor : E) :
    |⟪(plus + errPlus) - (minus + errMinus), anchor + errAnchor⟫_ℝ -
      ⟪plus - minus, anchor⟫_ℝ| ≤
      dotErrorBudget (plus - minus) anchor (errPlus - errMinus) errAnchor := by
  have decomposed : (plus + errPlus) - (minus + errMinus) =
      (plus - minus) + (errPlus - errMinus) := by abel
  rw [decomposed]
  exact inner_perturbation_bound _ _ _ _

/-- Identical additive errors in the two candidate keys cancel exactly. -/
theorem shared_key_error_cancels (plus minus anchor commonError errAnchor : E) :
    ⟪(plus + commonError) - (minus + commonError), anchor + errAnchor⟫_ℝ -
      ⟪plus - minus, anchor⟫_ℝ = ⟪plus - minus, errAnchor⟫_ℝ := by
  have cancel : (plus + commonError) - (minus + commonError) = plus - minus := by abel
  rw [cancel, inner_add_right]
  ring

end InnerBudget

/-- A strict factorwise perturbation budget preserves the factor's strict sign. -/
theorem strict_scalar_sign_of_error (base realized : ℝ) (small : |realized - base| < |base|) :
    (0 < realized ↔ 0 < base) ∧ (realized < 0 ↔ base < 0) := by
  have nonzero : base ≠ 0 := abs_pos.mp ((abs_nonneg _).trans_lt small)
  have signedBounds := abs_lt.mp small
  rcases lt_or_gt_of_ne nonzero with negative | positive
  · rw [abs_of_neg negative] at signedBounds
    have realizedNegative : realized < 0 := by linarith [signedBounds.2]
    exact ⟨iff_of_false (not_lt_of_ge realizedNegative.le) (not_lt_of_ge negative.le),
      iff_of_true realizedNegative negative⟩
  · rw [abs_of_pos positive] at signedBounds
    have realizedPositive : 0 < realized := by linarith [signedBounds.1]
    exact ⟨iff_of_true realizedPositive positive,
      iff_of_false (not_lt_of_ge realizedPositive.le) (not_lt_of_ge positive.le)⟩

/-- Preserving each factor's strict sign preserves both signs of the product. -/
theorem strict_product_sign_of_factor_errors (x y realizedX realizedY : ℝ)
    (smallX : |realizedX - x| < |x|) (smallY : |realizedY - y| < |y|) :
    (0 < realizedX * realizedY ↔ 0 < x * y) ∧
    (realizedX * realizedY < 0 ↔ x * y < 0) := by
  obtain ⟨xp, xn⟩ := strict_scalar_sign_of_error x realizedX smallX
  obtain ⟨yp, yn⟩ := strict_scalar_sign_of_error y realizedY smallY
  constructor
  · rw [mul_pos_iff, mul_pos_iff, xp, yp, xn, yn]
  · rw [mul_neg_iff, mul_neg_iff, xp, yp, xn, yn]

section Margin

variable {Q K : Type*} [NormedAddCommGroup Q] [InnerProductSpace ℝ Q]
  [NormedAddCommGroup K] [InnerProductSpace ℝ K]

def anchorMargin (q queryAnchor : Q) (plus minus keyAnchor : K) : ℝ :=
  anchorScore q queryAnchor plus keyAnchor - anchorScore q queryAnchor minus keyAnchor

/-- The exact margin uses the observed query factor and the key-difference factor. -/
theorem anchor_margin_factorization (q queryAnchor : Q) (plus minus keyAnchor : K) :
    anchorMargin q queryAnchor plus minus keyAnchor =
      ⟪q, queryAnchor⟫_ℝ * ⟪plus - minus, keyAnchor⟫_ℝ := by
  simp only [anchorMargin, anchorScore, inner_sub_left, mul_sub]

/-- Budget both observed factors before assessing the pairwise ranking. -/
theorem anchor_margin_sign_certificate (q queryAnchor errQ errQueryAnchor : Q)
    (plus minus keyAnchor errPlus errMinus errKeyAnchor : K)
    (querySmall : dotErrorBudget q queryAnchor errQ errQueryAnchor < |⟪q, queryAnchor⟫_ℝ|)
    (keySmall : dotErrorBudget (plus - minus) keyAnchor (errPlus - errMinus) errKeyAnchor <
      |⟪plus - minus, keyAnchor⟫_ℝ|) :
    let initial := anchorMargin q queryAnchor plus minus keyAnchor
    let realized := anchorMargin (q + errQ) (queryAnchor + errQueryAnchor)
      (plus + errPlus) (minus + errMinus) (keyAnchor + errKeyAnchor)
    (0 < realized ↔ 0 < initial) ∧ (realized < 0 ↔ initial < 0) := by
  have queryBound := (inner_perturbation_bound q queryAnchor errQ errQueryAnchor).trans_lt querySmall
  have keyBound := (key_difference_perturbation_bound plus minus keyAnchor errPlus errMinus errKeyAnchor)
    |>.trans_lt keySmall
  simp only [anchor_margin_factorization]
  exact strict_product_sign_of_factor_errors _ _ _ _ queryBound keyBound

end Margin

/-- Equality of one factor's error budget and original magnitude can yield a tie. -/
theorem equality_budget_can_tie :
    dotErrorBudget (1 : ℝ) 1 (-1) 0 = |⟪(1 : ℝ), (1 : ℝ)⟫_ℝ| ∧
    |⟪(1 : ℝ) + (-1), (1 : ℝ)⟫_ℝ - ⟪(1 : ℝ), (1 : ℝ)⟫_ℝ| = 1 ∧
    0 < anchorMargin (1 : ℝ) 1 (1 : ℝ) 0 1 ∧
    anchorMargin ((1 : ℝ) + (-1)) 1 (1 : ℝ) 0 1 = 0 := by
  norm_num [anchor_margin_factorization, dotErrorBudget, RCLike.inner_apply, Real.norm_eq_abs]

end KAM.AnchorMarginStability
