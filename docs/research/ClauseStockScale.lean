import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## A shared-stock threshold for two strict layouts

The exact deterministic result uses a single signed stock margin in both
layouts. The subsequent results take an abstract monotone, optionally
symmetric cumulative distribution function. Gaussian integration, its
limit, and its tail bound are treated in the companion analysis.
-/

namespace KAM.ClauseStockScale

def strictSuccess (stock gain first second : ℝ) : Prop :=
  0 < stock + gain * first ∧ 0 < stock + gain * second

theorem strict_iff_positive_min (stock gain first second : ℝ) (hg : 0 ≤ gain) :
    strictSuccess stock gain first second ↔ 0 < stock + gain * min first second := by
  unfold strictSuccess
  rcases le_total first second with h | h
  · rw [min_eq_left h]
    refine ⟨And.left, fun hFirst => ⟨hFirst, ?_⟩⟩
    exact lt_of_lt_of_le hFirst (add_le_add_left (mul_le_mul_of_nonneg_left h hg) stock)
  · rw [min_eq_right h]
    refine ⟨And.right, fun hSecond => ⟨?_, hSecond⟩⟩
    exact lt_of_lt_of_le hSecond (add_le_add_left (mul_le_mul_of_nonneg_left h hg) stock)

/-- Strict success uses the open stock threshold. Equality fails. -/
theorem strict_iff_stock_gt (stock gain first second : ℝ) (hg : 0 ≤ gain) :
    strictSuccess stock gain first second ↔ -(gain * min first second) < stock := by
  rw [strict_iff_positive_min stock gain first second hg]
  constructor <;> intro h <;> linarith only [h]

theorem positive_min_iff_both_positive (first second : ℝ) :
    0 < min first second ↔ 0 < first ∧ 0 < second := by
  exact lt_min_iff

/-- A positive gain preserves the signs of the scaled branch minimum. -/
theorem scaled_min_sign (gain first second : ℝ) (hg : 0 < gain) :
    ((0 < gain * min first second) ↔ 0 < min first second) ∧
      ((gain * min first second = 0) ↔ min first second = 0) ∧
      ((gain * min first second < 0) ↔ min first second < 0) := by
  refine ⟨mul_pos_iff_of_pos_left hg, mul_eq_zero_iff_left hg.ne', ?_⟩
  rw [← neg_pos, ← mul_neg, mul_pos_iff_of_pos_left hg, neg_pos]

/-- Multiplying stock and gain by the same positive number preserves both strict comparisons. -/
theorem joint_scale_invariant (stock gain first second scale : ℝ) (hs : 0 < scale) :
    strictSuccess (scale * stock) (scale * gain) first second ↔
      strictSuccess stock gain first second := by
  unfold strictSuccess
  rw [show scale * stock + scale * gain * first = scale * (stock + gain * first) by ring,
    show scale * stock + scale * gain * second = scale * (stock + gain * second) by ring]
  simp only [mul_pos_iff_of_pos_left hs]

noncomputable def cdfAtGain (F : ℝ → ℝ) (gain sigma margin : ℝ) : ℝ :=
  F (gain * margin / sigma)

theorem cdf_joint_scale_invariant (F : ℝ → ℝ) (gain sigma margin scale : ℝ)
    (hs : 0 < sigma) (hc : 0 < scale) :
    cdfAtGain F (scale * gain) (scale * sigma) margin = cdfAtGain F gain sigma margin := by
  unfold cdfAtGain
  congr 1
  field_simp [hs.ne', hc.ne']

theorem cdf_increases_with_gain (F : ℝ → ℝ) (hF : Monotone F) (sigma margin : ℝ)
    (hs : 0 < sigma) (hm : 0 ≤ margin) :
    Monotone (fun gain => cdfAtGain F gain sigma margin) := by
  intro a b h
  exact hF (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right h hm) hs.le)

theorem cdf_decreases_with_gain (F : ℝ → ℝ) (hF : Monotone F) (sigma margin : ℝ)
    (hs : 0 < sigma) (hm : margin ≤ 0) :
    Antitone (fun gain => cdfAtGain F gain sigma margin) := by
  intro a b h
  exact hF (div_le_div_of_nonneg_right (mul_le_mul_of_nonpos_right h hm) hs.le)

theorem cdf_zero_margin (F : ℝ → ℝ) (symm : ∀ y, F (-y) = 1 - F y) (gain sigma : ℝ) :
    cdfAtGain F gain sigma 0 = 1 / 2 := by
  have h := symm 0
  rw [neg_zero] at h
  simp only [cdfAtGain, mul_zero, zero_div]
  linarith only [h]

/-- For margins +2 and −1, the equally weighted response is above one half
at every strictly positive gain for any strictly increasing symmetric CDF.
The companion analytic example uses the Gaussian limits and derivative. -/
theorem two_family_above_half (F : ℝ → ℝ) (hF : StrictMono F) (symm : ∀ y, F (-y) = 1 - F y)
    (gain : ℝ) (hg : 0 < gain) :
    1 / 2 < (cdfAtGain F gain 1 2 + cdfAtGain F gain 1 (-1)) / 2 := by
  have hl : gain < gain * 2 := by linarith only [hg]
  have hf := hF hl
  simp only [cdfAtGain, div_one, mul_neg, mul_one, symm]
  linarith only [hf]

noncomputable def uniformCDF (value : ℝ) : ℝ :=
  max 0 (min 1 ((value + 1) / 2))

/-- A finite exact witness using the CDF of uniform stock on [−1, 1]. -/
theorem uniform_two_family_nonmonotone :
    let rate := fun gain =>
      (cdfAtGain uniformCDF gain 1 2 + cdfAtGain uniformCDF gain 1 (-1)) / 2
    rate 0 = 1 / 2 ∧ rate (1 / 2) = 5 / 8 ∧ rate 1 = 1 / 2 := by
  norm_num [cdfAtGain, uniformCDF, max_def, min_def]

#print axioms strict_iff_positive_min
#print axioms strict_iff_stock_gt
#print axioms positive_min_iff_both_positive
#print axioms scaled_min_sign
#print axioms joint_scale_invariant
#print axioms cdf_joint_scale_invariant
#print axioms cdf_increases_with_gain
#print axioms cdf_decreases_with_gain
#print axioms cdf_zero_margin
#print axioms two_family_above_half
#print axioms uniform_two_family_nonmonotone

end KAM.ClauseStockScale
