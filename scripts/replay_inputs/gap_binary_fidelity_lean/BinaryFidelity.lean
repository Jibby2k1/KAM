import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace BinaryFidelity

/-- The binary negative log likelihood for a signed log-odds score, given the class. -/
noncomputable def nll (positiveClass : Bool) (score : ℝ) : ℝ :=
  Real.log (1 + Real.exp (if positiveClass then -score else score))

/-- The label-free tolerance statistic, taking the worse shift over both classes. -/
noncomputable def maxClassShift (reference served : ℝ) : ℝ :=
  max |nll true served - nll true reference| |nll false served - nll false reference|

private theorem softplus_mono {x y : ℝ} (h : x ≤ y) :
    Real.log (1 + Real.exp x) ≤ Real.log (1 + Real.exp y) :=
  Real.log_le_log (by positivity) (add_le_add_left (Real.exp_le_exp.mpr h) 1)

/-- The difference between the two counterfactual losses recovers the signed score. -/
theorem nll_class_difference (score : ℝ) :
    nll false score - nll true score = score := by
  have factor : 1 + Real.exp score = Real.exp score * (1 + Real.exp (-score)) := by
    rw [mul_add, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one, add_comm]
  simp only [nll, Bool.false_eq_true, if_false, if_true]
  rw [factor, Real.log_mul (Real.exp_ne_zero score) (by positivity), Real.log_exp]
  ring

/-- The stable E226 loss formula agrees with the positive-class NLL over the reals. -/
theorem nll_stable_formula (score : ℝ) :
    nll true score = max 0 (-score) + Real.log (1 + Real.exp (-|score|)) := by
  by_cases nonneg : 0 ≤ score
  · rw [abs_of_nonneg nonneg, max_eq_left (neg_nonpos.mpr nonneg), zero_add]
    rfl
  · have neg : score < 0 := lt_of_not_ge nonneg
    rw [abs_of_neg neg, neg_neg, max_eq_right (neg_nonneg.mpr neg.le)]
    change nll true score = -score + nll false score
    linarith only [nll_class_difference score]

/-- The classwise losses move oppositely, and their absolute shifts partition score drift. -/
theorem classwise_total_shift (reference served : ℝ) :
    |nll true served - nll true reference| + |nll false served - nll false reference| =
      |served - reference| := by
  rcases le_total reference served with increases | decreases
  · have hTrue : nll true served ≤ nll true reference := softplus_mono (neg_le_neg increases)
    have hFalse : nll false reference ≤ nll false served := softplus_mono increases
    rw [abs_of_nonpos (sub_nonpos.mpr hTrue), abs_of_nonneg (sub_nonneg.mpr hFalse),
      abs_of_nonneg (sub_nonneg.mpr increases)]
    linarith only [nll_class_difference reference, nll_class_difference served]
  · have hTrue : nll true reference ≤ nll true served := softplus_mono (neg_le_neg decreases)
    have hFalse : nll false served ≤ nll false reference := softplus_mono decreases
    rw [abs_of_nonneg (sub_nonneg.mpr hTrue), abs_of_nonpos (sub_nonpos.mpr hFalse),
      abs_of_nonpos (sub_nonpos.mpr decreases)]
    linarith only [nll_class_difference reference, nll_class_difference served]

/-- Score drift controls both losses. The maximum loss shift also controls half the drift. -/
theorem classwise_shift_bounds (reference served : ℝ) :
    |served - reference| / 2 ≤ maxClassShift reference served ∧
      maxClassShift reference served ≤ |served - reference| := by
  rw [← classwise_total_shift reference served]
  unfold maxClassShift
  constructor
  · linarith only [le_max_left |nll true served - nll true reference|
      |nll false served - nll false reference|, le_max_right
      |nll true served - nll true reference| |nll false served - nll false reference|]
  · exact max_le (le_add_of_nonneg_right (abs_nonneg _)) (le_add_of_nonneg_left (abs_nonneg _))

/-- Opposite signed scores split the shift exactly in half, attaining the converse bound. -/
theorem classwise_shift_of_reversal (score : ℝ) : maxClassShift score (-score) = |score| := by
  have h : |nll false score - nll true score| = |score| :=
    congrArg abs (nll_class_difference score)
  unfold maxClassShift
  have flippedTrue : nll true (-score) = nll false score := by simp [nll]
  have flippedFalse : nll false (-score) = nll true score := rfl
  rw [flippedTrue, flippedFalse, abs_sub_comm (nll true score) (nll false score), max_self, h]

/-- Even exact strict prediction agreement can coexist with arbitrarily large loss drift. -/
theorem agreement_allows_large_classwise_shift (tolerance : ℝ) (nonneg : 0 ≤ tolerance) :
    ∃ reference served : ℝ, 0 < reference * served ∧ tolerance < maxClassShift reference served := by
  refine ⟨1, 2 * tolerance + 2, ?_, ?_⟩
  · rw [one_mul]
    linarith only [nonneg]
  · have lower := (classwise_shift_bounds 1 (2 * tolerance + 2)).1
    rw [abs_of_nonneg (by linarith only [nonneg])] at lower
    linarith only [lower]

/-- A strict winner survives every perturbation in the closed error ball exactly below its margin. -/
theorem prediction_radius_iff (reference radius : ℝ) (nonneg : 0 ≤ radius) :
    (∀ served, |served - reference| ≤ radius → 0 < reference * served) ↔
      radius < |reference| := by
  constructor
  · intro stable
    by_contra! tooLarge
    have hZero := stable 0 (by simpa using tooLarge)
    simp at hZero
  · intro margin served drift
    have bounds := abs_le.mp drift
    rcases le_or_gt 0 reference with pos | neg
    · rw [abs_of_nonneg pos] at margin
      exact mul_pos (lt_of_le_of_lt nonneg margin) (by linarith only [bounds.1, margin])
    · rw [abs_of_neg neg] at margin
      exact mul_pos_of_neg_of_neg neg (by linarith only [bounds.2, margin])

/-- The worse classwise shift needed to reach a tie, from either side of zero. -/
noncomputable def tieTolerance (reference : ℝ) : ℝ :=
  Real.log (1 + Real.exp |reference|) - Real.log 2

private theorem nll_sum_ge_two_log_two (score : ℝ) :
    2 * Real.log 2 ≤ nll true score + nll false score := by
  have halfSquare (x : ℝ) : Real.exp (x / 2) ^ 2 = Real.exp x := by
    rw [pow_two, ← Real.exp_add]
    congr 1
    ring
  have halfProduct : Real.exp (score / 2) * Real.exp (-score / 2) = 1 := by
    rw [← Real.exp_add, show score / 2 + -score / 2 = 0 by ring, Real.exp_zero]
  have fullProduct : Real.exp (-score) * Real.exp score = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  have sum : 2 ≤ Real.exp (-score) + Real.exp score := by
    nlinarith only [sq_nonneg (Real.exp (score / 2) - Real.exp (-score / 2)),
      halfSquare score, halfSquare (-score), halfProduct]
  calc
    2 * Real.log 2 = Real.log (2 * 2) := by
      rw [Real.log_mul (by norm_num) (by norm_num)]
      ring
    _ ≤ Real.log ((1 + Real.exp (-score)) * (1 + Real.exp score)) := by
      apply Real.log_le_log (by norm_num)
      nlinarith only [sum, fullProduct]
    _ = nll true score + nll false score := Real.log_mul (by positivity) (by positivity)

/-- The classwise tolerance bound is attained by a served tie. -/
theorem classwise_shift_to_tie (reference : ℝ) :
    maxClassShift reference 0 = tieTolerance reference := by
  have hTrueZero : nll true 0 = Real.log 2 := by norm_num [nll]
  have hFalseZero : nll false 0 = Real.log 2 := by norm_num [nll]
  have sum := nll_sum_ge_two_log_two reference
  by_cases nonneg : 0 ≤ reference
  · have trueLe : nll true reference ≤ nll true 0 := softplus_mono (neg_le_neg nonneg)
    have falseGe : nll false 0 ≤ nll false reference := softplus_mono nonneg
    unfold maxClassShift tieTolerance
    rw [abs_of_nonneg (sub_nonneg.mpr trueLe), abs_of_nonpos (sub_nonpos.mpr falseGe),
      max_eq_right (by linarith only [hTrueZero, hFalseZero, sum]),
      hFalseZero, abs_of_nonneg nonneg]
    change -(Real.log 2 - nll false reference) = nll false reference - Real.log 2
    ring
  · have neg : reference < 0 := lt_of_not_ge nonneg
    have trueGe : nll true 0 ≤ nll true reference := softplus_mono (neg_le_neg neg.le)
    have falseLe : nll false reference ≤ nll false 0 := softplus_mono neg.le
    unfold maxClassShift tieTolerance
    rw [abs_of_nonpos (sub_nonpos.mpr trueGe), abs_of_nonneg (sub_nonneg.mpr falseLe),
      max_eq_left (by linarith only [hTrueZero, hFalseZero, sum]),
      hTrueZero, abs_of_neg neg]
    change -(Real.log 2 - nll true reference) = nll true reference - Real.log 2
    ring

/-- A label-free NLL gate guarantees a strict winner precisely below the shift to a tie. -/
theorem classwise_prediction_radius_iff (reference tolerance : ℝ) (nonneg : 0 ≤ tolerance) :
    (∀ served, maxClassShift reference served ≤ tolerance → 0 < reference * served) ↔
      tolerance < tieTolerance reference := by
  constructor
  · intro stable
    by_contra! tooLarge
    have hZero := stable 0 (by simpa only [classwise_shift_to_tie] using tooLarge)
    simp at hZero
  · intro threshold served fidelity
    have hTrueZero : nll true 0 = Real.log 2 := by norm_num [nll]
    have hFalseZero : nll false 0 = Real.log 2 := by norm_num [nll]
    have hTrue := (le_max_left _ _).trans fidelity
    have hFalse := (le_max_right _ _).trans fidelity
    rcases lt_trichotomy reference 0 with neg | zero | pos
    · have servedNeg : served < 0 := by
        by_contra! servedNonneg
        have lower : nll true served ≤ nll true 0 := softplus_mono (neg_le_neg servedNonneg)
        rw [tieTolerance, abs_of_neg neg, ← hTrueZero] at threshold
        change tolerance < nll true reference - nll true 0 at threshold
        linarith only [neg_le_abs (nll true served - nll true reference), hTrue, lower, threshold]
      exact mul_pos_of_neg_of_neg neg servedNeg
    · rw [zero, ← classwise_shift_to_tie] at threshold
      have zeroShift : maxClassShift 0 0 = 0 := by simp [maxClassShift]
      rw [zeroShift] at threshold
      exact False.elim ((not_le_of_gt threshold) nonneg)
    · have servedPos : 0 < served := by
        by_contra! servedNonpos
        have lower : nll false served ≤ nll false 0 := softplus_mono servedNonpos
        rw [tieTolerance, abs_of_pos pos, ← hFalseZero] at threshold
        change tolerance < nll false reference - nll false 0 at threshold
        linarith only [neg_le_abs (nll false served - nll false reference), hFalse, lower, threshold]
      exact mul_pos pos servedPos

/-- Mirrored E226 score from the two raw letter margins. -/
noncomputable def mirrored (first second : ℝ) : ℝ := (first - second) / 2

/-- The positional offset that would make either one-pass orientation exact for this item. -/
noncomputable def itemCenter (first second : ℝ) : ℝ := (first + second) / 2

/-- Apply the fixed letter-space center, then undo the candidate-order permutation. -/
noncomputable def onePass (reversed : Bool) (first second offset : ℝ) : ℝ :=
  if reversed then offset - second else first - offset

/-- Choosing either orientation leaves the same absolute positional-centering error. -/
theorem one_pass_drift (reversed : Bool) (first second offset : ℝ) :
    |onePass reversed first second offset - mirrored first second| =
      |itemCenter first second - offset| := by
  cases reversed
  · congr 1
    simp [onePass, mirrored, itemCenter]
    ring
  · rw [abs_sub_comm (itemCenter first second) offset]
    congr 1
    simp [onePass, mirrored, itemCenter]
    ring

/-- An additional served-score perturbation composes with mismatched centering. -/
theorem perturbed_one_pass_certificate (reversed : Bool) (first second offset served radius : ℝ)
    (drift : |served - onePass reversed first second offset| ≤ radius) :
    let budget := |itemCenter first second - offset| + radius
    maxClassShift (mirrored first second) served ≤ budget ∧
      (budget < |mirrored first second| → 0 < mirrored first second * served) := by
  dsimp only
  have scoreDrift : |served - mirrored first second| ≤ |itemCenter first second - offset| + radius :=
    calc
      |served - mirrored first second| ≤
          |served - onePass reversed first second offset| +
            |onePass reversed first second offset - mirrored first second| := abs_sub_le _ _ _
      _ ≤ |itemCenter first second - offset| + radius := by
        rw [one_pass_drift]
        linarith only [drift]
  refine ⟨(classwise_shift_bounds _ _).2.trans scoreDrift, ?_⟩
  intro margin
  exact (prediction_radius_iff _ _ ((abs_nonneg _).trans scoreDrift)).mpr margin served scoreDrift

end BinaryFidelity
