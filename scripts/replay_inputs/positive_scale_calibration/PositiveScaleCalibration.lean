import FrozenHeadConvergence

/-!
A binary signed gold margin records the gold logit minus the other logit.
A positive scale preserves the strict decision and the tie. The logistic loss
on any fixed finite margin panel is convex in the common scale.
-/

namespace KAM.PositiveScaleCalibration

open scoped BigOperators
open KAM.FrozenHeadConvergence (logistic slopeAt curvatureAt logistic_derivative
  slope_derivative logistic_convex)

theorem sign_and_tie (margin scale : ℝ) (positive : 0 < scale) :
    (0 < scale * margin ↔ 0 < margin) ∧
    (scale * margin = 0 ↔ margin = 0) ∧
    (scale * margin < 0 ↔ margin < 0) := by
  refine ⟨mul_pos_iff_of_pos_left positive, ?_, ?_⟩
  · simp [mul_eq_zero, positive.ne']
  · exact smul_neg_iff_of_pos_left positive

def strictSuccess {ι : Type*} (views : Finset ι) (margin : ι → ℝ) : Prop :=
  ∀ i ∈ views, 0 < margin i

theorem strict_all_view_success {ι : Type*} (views : Finset ι) (margin : ι → ℝ)
    (scale : ℝ) (positive : 0 < scale) :
    strictSuccess views (fun i => scale * margin i) ↔ strictSuccess views margin := by
  constructor
  · intro all i hi
    exact (sign_and_tie (margin i) scale positive).1.mp (all i hi)
  · intro all i hi
    exact (sign_and_tie (margin i) scale positive).1.mpr (all i hi)

noncomputable def strictPositiveCount {ι : Type*} (panel : Finset ι) (margin : ι → ℝ) : ℕ :=
  (panel.filter (fun i => 0 < margin i)).card

theorem strict_positive_count {ι : Type*} (panel : Finset ι) (margin : ι → ℝ)
    (scale : ℝ) (positive : 0 < scale) :
    strictPositiveCount panel (fun i => scale * margin i) = strictPositiveCount panel margin := by
  unfold strictPositiveCount
  congr 1
  exact Finset.filter_congr (fun i _ => (sign_and_tie (margin i) scale positive).1)

noncomputable def scaleTerm (margin scale : ℝ) : ℝ := logistic (scale * margin)

private theorem mix_mul (a b x y m : ℝ) :
    (a • x + b • y) * m = a • (x * m) + b • (y * m) := by
  simp only [smul_eq_mul]
  ring

private theorem logistic_strict_convex : StrictConvexOn ℝ Set.univ logistic := by
  apply strictConvexOn_univ_of_deriv2_pos
  · exact continuous_iff_continuousAt.mpr (fun x => (logistic_derivative x).continuousAt)
  · intro x
    have first : deriv logistic = slopeAt := funext (fun y => (logistic_derivative y).deriv)
    change 0 < deriv (deriv logistic) x
    rw [first, (slope_derivative x).deriv]
    unfold curvatureAt
    positivity

theorem scale_term_convex (margin : ℝ) : ConvexOn ℝ Set.univ (scaleTerm margin) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ a b ha hb hab
  simp only [scaleTerm, mix_mul]
  exact logistic_convex.2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab

theorem scale_term_strict_convex (margin : ℝ) (nonzero : margin ≠ 0) :
    StrictConvexOn ℝ Set.univ (scaleTerm margin) := by
  refine ⟨convex_univ, ?_⟩
  intro x _ y _ different a b ha hb hab
  simp only [scaleTerm, mix_mul]
  have scaledDifferent : x * margin ≠ y * margin := fun h =>
    different (mul_right_cancel₀ nonzero h)
  exact logistic_strict_convex.2 (Set.mem_univ _) (Set.mem_univ _) scaledDifferent ha hb hab

noncomputable def scaledNLLSum {ι : Type*} (panel : Finset ι) (margin : ι → ℝ)
    (scale : ℝ) : ℝ :=
  ∑ i ∈ panel, scaleTerm (margin i) scale

noncomputable def meanScaledNLL {ι : Type*} (panel : Finset ι) (margin : ι → ℝ)
    (scale : ℝ) : ℝ :=
  scaledNLLSum panel margin scale / (panel.card : ℝ)

theorem scaled_nll_sum_convex {ι : Type*} (panel : Finset ι) (margin : ι → ℝ) :
    ConvexOn ℝ Set.univ (scaledNLLSum panel margin) := by
  refine ⟨convex_univ, ?_⟩
  intro x hx y hy a b ha hb hab
  simp only [scaledNLLSum, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro i _
  exact (scale_term_convex (margin i)).2 hx hy ha hb hab

theorem scaled_nll_sum_strict_convex {ι : Type*} (panel : Finset ι) (margin : ι → ℝ)
    (oneNonzero : ∃ i ∈ panel, margin i ≠ 0) :
    StrictConvexOn ℝ Set.univ (scaledNLLSum panel margin) := by
  refine ⟨convex_univ, ?_⟩
  intro x hx y hy different a b ha hb hab
  simp only [scaledNLLSum, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_lt_sum
  · intro i _
    exact (scale_term_convex (margin i)).2 hx hy ha.le hb.le hab
  · obtain ⟨i, hi, nonzero⟩ := oneNonzero
    exact ⟨i, hi, (scale_term_strict_convex (margin i) nonzero).2 hx hy different ha hb hab⟩

theorem mean_scaled_nll_convex {ι : Type*} (panel : Finset ι) (margin : ι → ℝ) :
    ConvexOn ℝ Set.univ (meanScaledNLL panel margin) := by
  refine ⟨convex_univ, ?_⟩
  intro x hx y hy a b ha hb hab
  simp only [meanScaledNLL, smul_eq_mul, ← mul_div_assoc, ← add_div]
  exact div_le_div_of_nonneg_right ((scaled_nll_sum_convex panel margin).2 hx hy ha hb hab)
    (by positivity)

theorem mean_scaled_nll_strict_convex {ι : Type*} (panel : Finset ι) (margin : ι → ℝ)
    (oneNonzero : ∃ i ∈ panel, margin i ≠ 0) :
    StrictConvexOn ℝ Set.univ (meanScaledNLL panel margin) := by
  refine ⟨convex_univ, ?_⟩
  intro x hx y hy different a b ha hb hab
  have sumStrict :=
    (scaled_nll_sum_strict_convex panel margin oneNonzero).2 hx hy different ha hb hab
  obtain ⟨i, hi, _⟩ := oneNonzero
  have cardPositive : (0 : ℝ) < panel.card := by
    exact_mod_cast Finset.card_pos.mpr ⟨i, hi⟩
  simp only [meanScaledNLL, smul_eq_mul, ← mul_div_assoc, ← add_div]
  exact div_lt_div_of_pos_right sumStrict cardPositive

/-- A two-item witness, with exact means and with no tied margin. -/
theorem lower_nll_can_have_lower_strict_accuracy :
    let panel : Finset Bool := {false, true}
    ∃ higher lower : Bool → ℝ,
      (∀ i, higher i ≠ 0 ∧ lower i ≠ 0) ∧
      strictPositiveCount panel higher = 1 ∧ strictPositiveCount panel lower = 0 ∧
      meanScaledNLL panel higher 1 = Real.log 12 / 2 ∧
      meanScaledNLL panel lower 1 = Real.log 9 / 2 ∧
      meanScaledNLL panel lower 1 < meanScaledNLL panel higher 1 := by
  dsimp only
  let higher : Bool → ℝ := fun i => if i then Real.log 2 else -Real.log 7
  let lower : Bool → ℝ := fun _ => -Real.log 2
  have log2pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have log7pos : 0 < Real.log 7 := Real.log_pos (by norm_num)
  have lossPos : logistic (Real.log 2) = Real.log (3 / 2) := by
    unfold logistic
    rw [Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    congr 1
    norm_num
  have lossNeg2 : logistic (-Real.log 2) = Real.log 3 := by
    unfold logistic
    rw [neg_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    congr 1
    norm_num
  have lossNeg7 : logistic (-Real.log 7) = Real.log 8 := by
    unfold logistic
    rw [neg_neg, Real.exp_log (by norm_num : (0 : ℝ) < 7)]
    congr 1
    norm_num
  have sumHigher : Real.log 8 + Real.log (3 / 2) = Real.log 12 := by
    rw [← Real.log_mul (by norm_num : (8 : ℝ) ≠ 0) (by norm_num : (3 / 2 : ℝ) ≠ 0)]
    norm_num
  have sumLower : Real.log 3 + Real.log 3 = Real.log 9 := by
    rw [← Real.log_mul (by norm_num : (3 : ℝ) ≠ 0) (by norm_num : (3 : ℝ) ≠ 0)]
    norm_num
  have higherMean : meanScaledNLL ({false, true} : Finset Bool) higher 1 = Real.log 12 / 2 := by
    simp [meanScaledNLL, scaledNLLSum, scaleTerm, higher, Finset.sum_insert,
      show false ∉ ({true} : Finset Bool) from by decide, lossPos, lossNeg7, sumHigher]
  have lowerMean : meanScaledNLL ({false, true} : Finset Bool) lower 1 = Real.log 9 / 2 := by
    simp [meanScaledNLL, scaledNLLSum, scaleTerm, lower,
      show false ∉ ({true} : Finset Bool) from by decide, lossNeg2]
    linarith [sumLower]
  refine ⟨higher, lower, ?_, ?_, ?_, higherMean, lowerMean, ?_⟩
  · intro i
    cases i <;> simp [higher, lower, log2pos.ne', log7pos.ne']
  · simp [strictPositiveCount, higher, Finset.filter_insert, Finset.filter_singleton,
      log2pos, not_lt_of_ge log7pos.le]
  · simp [strictPositiveCount, lower, Finset.filter_insert,
      not_lt_of_ge log2pos.le]
  · rw [higherMean, lowerMean]
    have order : Real.log 9 < Real.log 12 :=
      Real.log_lt_log (by norm_num) (by norm_num)
    exact div_lt_div_of_pos_right order (by norm_num)

end KAM.PositiveScaleCalibration
