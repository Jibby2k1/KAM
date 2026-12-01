import EvidenceLoss

namespace KAM.BalancedAddressLoss

open KAM.EvidenceLoss (choiceLoss pooled_choice_loss_le_mean pooled_loss_odds_penalty
  choiceLoss_nonneg mirrored_success_of_low_loss)

/-- A valid address swap requires opposite labels. Raw margins are
`center + contrast` and `center - contrast`. -/
noncomputable def pairedLoss (center contrast : ℝ) : ℝ :=
  (choiceLoss (contrast + center) + choiceLoss (contrast - center)) / 2

theorem zero_center (contrast : ℝ) : pairedLoss 0 contrast = choiceLoss contrast := by
  simp only [pairedLoss, add_zero, sub_zero]
  ring

theorem center_penalty (center contrast : ℝ) : choiceLoss contrast ≤ pairedLoss center contrast := by
  have h := pooled_choice_loss_le_mean (contrast+center) (contrast-center)
  rw [show (contrast + center + (contrast-center))/2 = contrast by ring] at h
  exact h

theorem strict_center_penalty (center contrast : ℝ) (nonzero : center ≠ 0) :
    choiceLoss contrast < pairedLoss center contrast := by
  let l := contrast + center
  let r := contrast - center
  have different : Real.exp (-l/2) ≠ Real.exp (-r/2) := by
    intro eq
    have h := Real.exp_injective eq
    exact nonzero (by dsimp [l,r] at h; linarith)
  have positive : 0 < (Real.exp (-l/2) - Real.exp (-r/2))^2 :=
    sq_pos_of_ne_zero (sub_ne_zero.mpr different)
  have mean : (l+r)/2 = contrast := by dsimp [l,r]; ring
  have odds_excess := pooled_loss_odds_penalty l r
  rw [show -(l+r)/2 = -contrast by linarith] at odds_excess
  have product : (1 + Real.exp (-contrast))^2 < (1 + Real.exp (-l)) * (1 + Real.exp (-r)) := by
    linarith
  have compare := Real.log_lt_log (by positivity) product
  rw [pow_two, Real.log_mul (by positivity) (by positivity),
    Real.log_mul (by positivity) (by positivity)] at compare
  unfold choiceLoss pairedLoss
  change Real.log (1 + Real.exp (-contrast)) <
      (Real.log (1+Real.exp (-l)) + Real.log (1+Real.exp (-r)))/2
  linarith

theorem minimum_at_zero_center (center contrast : ℝ) :
    pairedLoss center contrast = choiceLoss contrast ↔ center = 0 := by
  constructor
  · intro eq
    by_contra n
    exact (ne_of_gt (strict_center_penalty center contrast n)) eq
  · rintro rfl
    exact zero_center contrast

theorem address_invariant_mean_loss_at_least_random (rawMargin : ℝ) :
    Real.log 2 ≤ pairedLoss rawMargin 0 := by
  simpa [choiceLoss, show (1 + 1 : ℝ) = 2 by norm_num] using center_penalty rawMargin 0

theorem address_invariant_attains_random_only_at_tie (rawMargin : ℝ) :
    pairedLoss rawMargin 0 = Real.log 2 ↔ rawMargin = 0 := by
  simpa [choiceLoss, show (1 + 1 : ℝ) = 2 by norm_num] using minimum_at_zero_center rawMargin 0

private theorem strict_antitone_loss : StrictAnti choiceLoss := by
  intro a b lt
  unfold choiceLoss
  apply Real.log_lt_log (by positivity)
  apply add_lt_add_left
  exact Real.exp_lt_exp.mpr (neg_lt_neg lt)

theorem increasing_address_contrast_reduces_loss (center a b : ℝ) (lt : a < b) :
    pairedLoss center b < pairedLoss center a := by
  unfold pairedLoss
  have positive := strict_antitone_loss (add_lt_add_right lt center)
  have negative := strict_antitone_loss (sub_lt_sub_right lt center)
  linarith

theorem better_than_random_requires_positive_contrast (center contrast : ℝ)
    (low : pairedLoss center contrast < Real.log 2) : 0 < contrast := by
  have h := mirrored_success_of_low_loss (contrast+center) (contrast-center) low
  linarith

theorem both_addresses_correct_iff (center contrast : ℝ) :
    (0 < center + contrast ∧ center - contrast < 0) ↔ |center| < contrast := by
  rw [abs_lt]
  constructor
  · rintro ⟨h₀,h₁⟩
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨h₀,h₁⟩
    exact ⟨by linarith, by linarith⟩

private theorem nonpositive_margin_has_random_loss (margin : ℝ) (bad : margin ≤ 0) :
    Real.log 2 ≤ choiceLoss margin := by
  unfold choiceLoss
  apply Real.log_le_log (by norm_num)
  linarith [Real.one_le_exp_iff.mpr (show 0 ≤ -margin by linarith)]

theorem below_half_random_loss_forces_both_addresses (center contrast : ℝ)
    (low : pairedLoss center contrast < Real.log 2/2) : |center| < contrast := by
  apply (both_addresses_correct_iff center contrast).mp
  unfold pairedLoss at low
  constructor <;> by_contra! bad
  · have random := nonpositive_margin_has_random_loss (contrast+center) (by linarith)
    linarith [choiceLoss_nonneg (contrast-center)]
  · have random := nonpositive_margin_has_random_loss (contrast-center) (by linarith)
    linarith [choiceLoss_nonneg (contrast+center)]

theorem below_random_loss_can_still_tie_one_address :
    ∃ center contrast, pairedLoss center contrast < Real.log 2 ∧ center - contrast = 0 := by
  refine ⟨1,1,?_,by norm_num⟩
  have h := strict_antitone_loss (show (0:ℝ) < 1+1 by norm_num)
  unfold pairedLoss
  have zero : choiceLoss 0 = Real.log 2 := by norm_num [choiceLoss]
  rw [sub_self, zero]
  rw [zero] at h
  apply (div_lt_iff₀ (by norm_num : (0 : ℝ) < 2)).mpr
  simpa [mul_two] using add_lt_add_right h (Real.log 2)

end KAM.BalancedAddressLoss
