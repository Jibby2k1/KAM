import EntropyGap

/-!
For a single hit label or hit rate r, m is the forecast at the mean
standardized feature, p the fitted forecast and n its reflection.
All probabilistic applications assume interior forecasts. The realized
logit displacements include any clipping and calibration.
-/
namespace MirrorCost
noncomputable section
open EntropyGap Finset

def loss (r m : ℝ) := -(r * Real.log m + (1-r) * Real.log (1-m))
def excess (r m p n : ℝ) :=
  (loss r n - loss r p) - 2 * (loss r m - loss r p)
def cost (m p n : ℝ) := kl (pair m) (pair p) + kl (pair m) (pair n)
def offset (m p n : ℝ) := (logit p - logit m) + (logit n - logit m)

/-- Both gains use the fitted forecast as the destination. -/
theorem excess_gain (r m p n : ℝ) :
    excess r m p n =
      gain (pair r) (pair n) (pair p) - 2 * gain (pair r) (pair m) (pair p) := by
  simp [excess, loss, gain, pair]
  ring

/-- Exact error if the logit shifts do not cancel. -/
theorem error_identity (r m p n : ℝ) :
    excess r m p n - cost m p n = (m-r) * offset m p n := by
  simp [excess, loss, cost, offset, logit, kl, pair]
  ring

variable {m p n d : ℝ}

/-- The excess is independent of the observed label at symmetric shifts. -/
theorem mirror_identity (r : ℝ) (hp : logit p - logit m = d) (hn : logit n - logit m = -d) :
    excess r m p n = cost m p n := by
  apply sub_eq_zero.mp
  rw [error_identity, offset, hp, hn, add_neg_cancel, mul_zero]

theorem cost_nonneg (hm : 0 < m ∧ m < 1) (hp : 0 < p ∧ p < 1) (hn : 0 < n ∧ n < 1) :
    0 ≤ cost m p n := by
  have h := pair_law hm.1 hm.2
  exact add_nonneg (kl_properties (pair_law hp.1 hp.2) h).1
    (kl_properties (pair_law hn.1 hn.2) h).1

theorem mirror_nonneg (r : ℝ) (hm : 0 < m ∧ m < 1)
    (hp : 0 < p ∧ p < 1) (hn : 0 < n ∧ n < 1)
    (up : logit p - logit m = d) (down : logit n - logit m = -d) :
    0 ≤ excess r m p n := by
  rw [mirror_identity r up down]
  exact cost_nonneg hm hp hn

theorem mirror_pos (r : ℝ) (hm : 0 < m ∧ m < 1)
    (hp : 0 < p ∧ p < 1) (hn : 0 < n ∧ n < 1)
    (up : logit p - logit m = d) (down : logit n - logit m = -d) (hd : d ≠ 0) :
    0 < excess r m p n := by
  rw [mirror_identity r up down]
  have h := pair_law hm.1 hm.2
  have k := kl_properties (pair_law hp.1 hp.2) h
  refine add_pos_of_pos_of_nonneg (lt_of_le_of_ne k.1 ?_) (kl_properties (pair_law hn.1 hn.2) h).1
  intro he
  have e : m = p := congrFun (k.2.mp he.symm) true
  exact hd (up.symm.trans (sub_eq_zero.mpr (congrArg logit e.symm)))

theorem error_bound {r : ℝ} (hr : 0 ≤ r ∧ r ≤ 1) (hm : 0 ≤ m ∧ m ≤ 1) (p n : ℝ) :
    |excess r m p n - cost m p n| ≤ |offset m p n| := by
  have h : |m-r| ≤ 1 := abs_le.mpr ⟨by linarith [hm.1,hr.2], by linarith [hm.2,hr.1]⟩
  rw [error_identity, abs_mul]
  exact (mul_le_mul_of_nonneg_right h (abs_nonneg _)).trans_eq (one_mul _)

variable {ι : Type*} [Fintype ι]

/-- Weights may be token averages, indicators or bootstrap multiplicities. -/
theorem weighted_error (w r m p n : ι → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hr : ∀ i, 0 ≤ r i ∧ r i ≤ 1) (hm : ∀ i, 0 ≤ m i ∧ m i ≤ 1) :
    |(∑ i, w i * excess (r i) (m i) (p i) (n i)) -
      (∑ i, w i * cost (m i) (p i) (n i))| ≤ ∑ i, w i * |offset (m i) (p i) (n i)| := by
  rw [← sum_sub_distrib]
  apply (abs_sum_le_sum_abs _ _).trans
  apply sum_le_sum
  intro i _
  rw [← mul_sub, abs_mul, abs_of_nonneg (hw i)]
  exact mul_le_mul_of_nonneg_left (error_bound (hr i) (hm i) _ _) (hw i)

#print axioms excess_gain
#print axioms error_identity
#print axioms mirror_identity
#print axioms cost_nonneg
#print axioms mirror_nonneg
#print axioms mirror_pos
#print axioms error_bound
#print axioms weighted_error
end
end MirrorCost
